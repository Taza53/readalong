use rodio::Source;
use rubberband::{Options, Stretcher};
use std::collections::VecDeque;
use std::num::NonZero;
use std::sync::Arc;
use std::time::Duration;

const STRETCH_BLOCK: usize = 8_192;

/// A rodio source that changes tempo without changing pitch. Input chunks are
/// shared with the app, so seeking and speed changes never copy the track.
pub(crate) struct StretchSource {
    samples: Arc<Vec<f32>>,
    rate: u32,
    cursor: usize,
    speed: f32,
    stretcher: Option<Stretcher>,
    out: VecDeque<f32>,
    input_done: bool,
    output_done: bool,
    /// Polls with no output after the final block; ends the stream if stuck.
    stalled: usize,
    delay_left: usize,
}

impl StretchSource {
    pub(crate) fn new(
        samples: Arc<Vec<f32>>,
        rate: u32,
        speed: f32,
        start: usize,
        prime: bool,
    ) -> Self {
        let mut source = Self {
            samples,
            rate,
            cursor: start,
            speed,
            stretcher: None,
            out: VecDeque::new(),
            input_done: false,
            output_done: false,
            stalled: 0,
            delay_left: 0,
        };
        if (speed - 1.0).abs() >= 0.01 && source.cursor < source.samples.len() {
            let mut stretcher =
                Stretcher::new(rate, 1, Options::PROCESS_REALTIME, 1.0 / speed as f64, 1.0);
            stretcher.set_max_process_size(STRETCH_BLOCK as u32);
            source.delay_left = stretcher.start_delay() as usize;
            source.stretcher = Some(stretcher);
            if prime {
                // Prime enough output that swapping sources does not start with
                // silence while the stretcher builds its first stretch profile.
                let target = (rate as f32 * 0.4) as usize + source.delay_left + STRETCH_BLOCK;
                while source.out.len() < target
                    && !source.output_done
                    && source.cursor < source.samples.len()
                {
                    source.fill();
                }
                source.drop_delay();
            }
        }
        source
    }

    fn fill(&mut self) {
        let Some(stretcher) = self.stretcher.as_mut() else {
            return;
        };
        // Realtime mode also reports "no output yet" as the finished marker, so
        // only the state after the final block counts as the end of the audio.
        match stretcher.available() {
            Some(frames) if frames > 0 => {
                self.stalled = 0;
                let mut buf = vec![0.0f32; (frames as usize).min(STRETCH_BLOCK)];
                let got = stretcher.retrieve(&mut [&mut buf]) as usize;
                self.out.extend(buf[..got].iter().copied());
            }
            None if self.input_done => self.output_done = true,
            _ if self.input_done => {
                self.stalled += 1;
                if self.stalled > 32 {
                    self.output_done = true;
                }
            }
            _ => {
                let want = (stretcher.samples_required() as usize).clamp(1, STRETCH_BLOCK);
                let end = (self.cursor + want).min(self.samples.len());
                let final_block = end == self.samples.len();
                stretcher.process(&[&self.samples[self.cursor..end]], final_block);
                self.cursor = end;
                self.input_done = final_block;
            }
        }
    }

    fn drop_delay(&mut self) {
        let n = self.delay_left.min(self.out.len());
        self.out.drain(..n);
        self.delay_left -= n;
    }
}

impl Iterator for StretchSource {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if self.stretcher.is_none() {
            let sample = self.samples.get(self.cursor).copied();
            if sample.is_some() {
                self.cursor += 1;
            }
            return sample;
        }
        loop {
            if !self.out.is_empty() {
                self.drop_delay();
                if let Some(sample) = self.out.pop_front() {
                    return Some(sample);
                }
            }
            if self.output_done {
                return None;
            }
            self.fill();
        }
    }
}

impl Source for StretchSource {
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> NonZero<u16> {
        NonZero::new(1).unwrap()
    }

    fn sample_rate(&self) -> NonZero<u32> {
        NonZero::new(self.rate).unwrap()
    }

    fn total_duration(&self) -> Option<Duration> {
        let remaining = self.samples.len().saturating_sub(self.cursor) as f64;
        Some(Duration::from_secs_f64(
            remaining / self.rate as f64 / self.speed as f64,
        ))
    }
}
