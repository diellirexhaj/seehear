//! Puts pictures side by side, with the time of each one above it.

use crate::ffmpeg::Picture;
use anyhow::Result;

const GAP: u32 = 6;
const BAR: u32 = 26;
const SCALE: u32 = 3;
const PAPER: [u8; 3] = [18, 18, 20];
const INK: [u8; 3] = [255, 255, 255];

/// Five dots wide, seven high; one byte per row.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        ':' => [0, 0b00100, 0b00100, 0, 0b00100, 0b00100, 0],
        '.' => [0, 0, 0, 0, 0, 0b01100, 0b01100],
        _ => [0; 7],
    }
}

pub struct Canvas {
    pub width: u32,
    pub height: u32,
    rgb: Vec<u8>,
}

impl Canvas {
    pub fn new(width: u32, height: u32) -> Canvas {
        Canvas { width, height, rgb: PAPER.repeat((width * height) as usize) }
    }

    pub fn dot(&mut self, x: u32, y: u32, colour: [u8; 3]) {
        if x < self.width && y < self.height {
            let i = ((y * self.width + x) * 3) as usize;
            self.rgb[i..i + 3].copy_from_slice(&colour);
        }
    }

    pub fn write(&mut self, x: u32, y: u32, text: &str, scale: u32) {
        for (n, c) in (0u32..).zip(text.chars()) {
            for (row, bits) in (0u32..).zip(glyph(c)) {
                for column in (0..5).filter(|k| bits >> (4 - k) & 1 == 1) {
                    for (dx, dy) in (0..scale * scale).map(|i| (i % scale, i / scale)) {
                        self.dot(x + (n * 6 + column) * scale + dx, y + row * scale + dy, INK);
                    }
                }
            }
        }
    }

    fn place(&mut self, picture: &Picture, x: u32, y: u32) {
        let row = (picture.width * 3) as usize;
        for (n, line) in (0u32..).zip(picture.rgb.chunks_exact(row)) {
            let i = (((y + n) * self.width + x) * 3) as usize;
            self.rgb[i..i + row].copy_from_slice(line);
        }
    }

    pub fn jpeg(&self) -> Result<Vec<u8>> {
        jpeg(self.width, self.height, &self.rgb)
    }
}

pub fn jpeg(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let encoder = jpeg_encoder::Encoder::new(&mut out, 82);
    encoder.encode(rgb, width as u16, height as u16, jpeg_encoder::ColorType::Rgb)?;
    Ok(out)
}

/// How many fit into one picture an agent can still see sharply, and how
/// wide each one may be. Upright videos get narrow cells.
pub fn layout(width: u32, height: u32) -> (usize, usize, u32) {
    match f64::from(width) / f64::from(height.max(1)) {
        shape if shape < 0.8 => (4, 2, 640),
        shape if shape < 1.3 => (3, 3, 480),
        _ => (3, 4, 490),
    }
}

/// One sheet for pictures of the same size.
pub fn sheet(pictures: &[(String, Picture)], columns: usize) -> Canvas {
    let (w, h) = pictures.iter().fold((2, 2), |(w, h), (_, p)| (p.width.max(w), p.height.max(h)));
    let columns = columns.min(pictures.len()).max(1) as u32;
    let rows = (pictures.len() as u32).div_ceil(columns);
    let mut canvas = Canvas::new(columns * (w + GAP) + GAP, rows * (h + BAR + GAP) + GAP);
    for (n, (label, picture)) in (0u32..).zip(pictures) {
        let (x, y) = (GAP + n % columns * (w + GAP), GAP + n / columns * (h + BAR + GAP));
        canvas.write(x + 2, y + 2, label, SCALE);
        canvas.place(picture, x, y + BAR);
    }
    canvas
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(value: u8) -> Picture {
        Picture { width: 36, height: 64, rgb: vec![value; 36 * 64 * 3] }
    }

    #[test]
    fn a_sheet_holds_all_pictures() {
        let all: Vec<_> = (0..5).map(|i| (format!("0:0{i}.0"), picture(200))).collect();
        let jpeg = sheet(&all, 4).jpeg().unwrap();
        assert_eq!(&jpeg[..2], &[0xff, 0xd8]);
        let mut canvas = Canvas::new(80, 80);
        canvas.place(&picture(200), 6, 10);
        assert_eq!(canvas.rgb[(10 * 80 + 6) * 3], 200);
        assert_eq!(canvas.rgb[(9 * 80 + 6) * 3], PAPER[0]);
        assert_eq!(canvas.rgb[(10 * 80 + 42) * 3], PAPER[0]);
    }

    #[test]
    fn text_stays_inside() {
        let mut canvas = Canvas::new(20, 8);
        canvas.write(0, 0, "0:12.3", 1);
        assert!(canvas.rgb.chunks(3).any(|p| p == INK));
    }
}
