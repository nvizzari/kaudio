// Copyright (c) Kyutai, all rights reserved.
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

use crate::Result;

// `repr(C)` fixes the fields in their on-wire order and `packed` removes padding, so the struct
// has the layout of the 19-byte ID header and can be read straight from the bytes.
#[repr(C, packed)]
#[derive(Debug, Clone)]
pub struct OpusHead {
    pub magic_signature: [u8; 8],
    pub version: u8,
    pub channel_count: u8,
    pub pre_skip: u16,
    pub sample_rate: u32,
    pub output_gain: i16,
    pub mapping_family: u8,
}

const OPUS_HEAD_LEN: usize = std::mem::size_of::<OpusHead>();

impl OpusHead {
    pub fn from_slice(data: &[u8]) -> Result<Self> {
        let Ok(data) = <&[u8; OPUS_HEAD_LEN]>::try_from(data) else {
            return Err(crate::Error::OggUnexpectedLenForOpusHead(data.len()));
        };
        let head = Self::from_le_bytes(data);
        if &head.magic_signature != b"OpusHead" {
            return Err(crate::Error::OggUnexpectedSignature(head.magic_signature));
        }
        Ok(head)
    }

    /// Decodes the ID header `data`. Its fields are little-endian (RFC 7845 section 5.1), the
    /// host's byte order here, so the bytes are copied as they are.
    #[cfg(target_endian = "little")]
    fn from_le_bytes(data: &[u8; OPUS_HEAD_LEN]) -> Self {
        // SAFETY: `data` holds exactly `size_of::<Self>()` bytes, `read_unaligned` has no
        // alignment requirement, and every bit pattern is a valid value for the integer fields.
        unsafe { std::ptr::read_unaligned(data.as_ptr().cast::<Self>()) }
    }

    /// Decodes the ID header `data`. Its fields are little-endian (RFC 7845 section 5.1), so
    /// each one is converted to the host's byte order.
    #[cfg(target_endian = "big")]
    fn from_le_bytes(data: &[u8; OPUS_HEAD_LEN]) -> Self {
        Self::parse_le(data)
    }

    /// Decodes the ID header `data` field by field, whatever the host's byte order.
    #[cfg(any(target_endian = "big", test))]
    fn parse_le(data: &[u8; OPUS_HEAD_LEN]) -> Self {
        Self {
            magic_signature: data[0..8].try_into().unwrap(),
            version: data[8],
            channel_count: data[9],
            pre_skip: u16::from_le_bytes(data[10..12].try_into().unwrap()),
            sample_rate: u32::from_le_bytes(data[12..16].try_into().unwrap()),
            output_gain: i16::from_le_bytes(data[16..18].try_into().unwrap()),
            mapping_family: data[18],
        }
    }
}

// This must be an allowed value among 120, 240, 480, 960, 1920, and 2880.
// Using a different value would result in a BadArg "invalid argument" error when calling encode.
// https://opus-codec.org/docs/opus_api-1.2/group__opus__encoder.html#ga4ae9905859cd241ef4bb5c59cd5e5309
const OPUS_ENCODER_FRAME_SIZE: usize = 960;

/// Pre-skip written in the ID header, in 48 kHz samples.
const OPUS_PRE_SKIP: u16 = 3840;

pub struct Encoder {
    pw: ogg::PacketWriter<'static, Vec<u8>>,
    encoder: opus2::Encoder,
    total_data: usize,
    sample_rate: usize,
    /// Number of 48 kHz samples decoders drop at the start of the stream (RFC 7845 section 4.2).
    /// Single source of truth for the ID header and the end-trimming granule position (RFC 7845
    /// section 4.5), so the two always agree.
    pre_skip: u16,
    header_data: Vec<u8>,
    out_pcm: std::collections::VecDeque<f32>,
    opus_buf: Vec<u8>,
}

fn write_opus_header<W: std::io::Write>(w: &mut W, pre_skip: u16) -> std::io::Result<()> {
    use byteorder::WriteBytesExt;

    // https://wiki.xiph.org/OggOpus#ID_Header
    w.write_all(b"OpusHead")?;
    w.write_u8(1)?; // version
    w.write_u8(1)?; // channel count
    w.write_u16::<byteorder::LittleEndian>(pre_skip)?; // pre-skip
    w.write_u32::<byteorder::LittleEndian>(48000)?; //  sample-rate in Hz
    w.write_i16::<byteorder::LittleEndian>(0)?; // output gain Q7.8 in dB
    w.write_u8(0)?; // channel map
    Ok(())
}

fn write_opus_tags<W: std::io::Write>(w: &mut W, tags: &[(&str, &str)]) -> std::io::Result<()> {
    use byteorder::WriteBytesExt;

    // https://wiki.xiph.org/OggOpus#Comment_Header
    let vendor = "KyutaiMoshi";
    w.write_all(b"OpusTags")?;
    w.write_u32::<byteorder::LittleEndian>(vendor.len() as u32)?; // vendor string length
    w.write_all(vendor.as_bytes())?; // vendor string, UTF8 encoded
    w.write_u32::<byteorder::LittleEndian>(tags.len() as u32)?; // number of tags
    for (name, value) in tags {
        // Each tag is a `NAME=value` user comment, see
        // https://www.xiph.org/vorbis/doc/v-comment.html
        let comment = format!("{name}={value}");
        w.write_u32::<byteorder::LittleEndian>(comment.len() as u32)?;
        w.write_all(comment.as_bytes())?;
    }
    Ok(())
}

impl Encoder {
    pub fn new(sample_rate: usize) -> Result<Self> {
        Self::new_with_tags(sample_rate, &[])
    }

    /// An encoder whose comment header carries `tags`, `(name, value)` pairs
    /// written as `NAME=value` user comments (e.g. `("TITLE", "...")`). The
    /// names should be printable ASCII without `=`.
    pub fn new_with_tags(sample_rate: usize, tags: &[(&str, &str)]) -> Result<Self> {
        let encoder = opus2::Encoder::new(
            sample_rate as u32,
            opus2::Channels::Mono,
            opus2::Application::Voip,
        )?;
        let all_data = Vec::new();
        let mut pw = ogg::PacketWriter::new(all_data);
        let pre_skip = OPUS_PRE_SKIP;
        let mut head = Vec::new();
        write_opus_header(&mut head, pre_skip)?;
        pw.write_packet(head, 42, ogg::PacketWriteEndInfo::EndPage, 0)?;
        let mut tags_packet = Vec::new();
        write_opus_tags(&mut tags_packet, tags)?;
        pw.write_packet(tags_packet, 42, ogg::PacketWriteEndInfo::EndPage, 0)?;
        let header_data = {
            let inner = pw.inner_mut();
            let data = inner.to_vec();
            inner.clear();
            data
        };
        let out_pcm = std::collections::VecDeque::with_capacity(2 * OPUS_ENCODER_FRAME_SIZE);
        let opus_buf = vec![0u8; 50_000];
        Ok(Self {
            encoder,
            pw,
            header_data,
            total_data: 0,
            out_pcm,
            opus_buf,
            sample_rate,
            pre_skip,
        })
    }

    pub fn header_data(&self) -> &[u8] {
        self.header_data.as_slice()
    }

    pub fn encode_page(&mut self, pcm: &[f32]) -> Result<Vec<u8>> {
        let mut encoded = vec![];
        self.out_pcm.extend(pcm.iter());
        let nchunks = self.out_pcm.len() / OPUS_ENCODER_FRAME_SIZE;
        for _chunk_id in 0..nchunks {
            let mut chunk = Vec::with_capacity(OPUS_ENCODER_FRAME_SIZE);
            for _i in 0..OPUS_ENCODER_FRAME_SIZE {
                let v = match self.out_pcm.pop_front() {
                    None => return Err(crate::Error::OpusMissingPcm),
                    Some(v) => v,
                };
                chunk.push(v)
            }
            self.total_data += chunk.len();
            let size = self.encoder.encode_float(&chunk, &mut self.opus_buf)?;
            // The granule position uses a fixed rate of 48kHz even if the underlying audio uses a
            // different rate.
            // This does not matter when reading ogg files in chrome but should be set properly for
            // VLC to work.
            let absgp = self.granule_48k(self.total_data);
            if size > 0 {
                self.pw.write_packet(
                    self.opus_buf[..size].to_vec(),
                    42,
                    ogg::PacketWriteEndInfo::EndPage,
                    absgp,
                )?;
                let data = self.pw.inner_mut();
                if !data.is_empty() {
                    encoded.extend_from_slice(data);
                    data.clear()
                }
            }
        }
        Ok(encoded)
    }

    /// Ends the stream and returns its last Ogg pages, to be appended after everything returned
    /// by [`Encoder::encode_page`]. The buffered samples (less than one frame) are padded with
    /// silence and encoded, followed by enough extra frames to flush the encoder lookahead.
    ///
    /// Dropping the encoder without calling this truncates the stream: the buffered samples and
    /// the encoder lookahead are lost, and no page carries the end-of-stream flag.
    pub fn finish(mut self) -> Result<Vec<u8>> {
        // RFC 7845 section 4.5: the last page's granule position is the pre-skip plus the real
        // input length, in 48 kHz units, so decoders discard the padding encoded past it.
        let input_len = self.total_data + self.out_pcm.len();
        let end_granule = u64::from(self.pre_skip) + self.granule_48k(input_len);
        // The decoded audio lags the input by the encoder lookahead, which the pre-skip covers,
        // so frames are encoded until the decoded length reaches `end_granule`. The loop encodes
        // at least one frame, so even an empty stream gets an end-of-stream page.
        loop {
            let take = self.out_pcm.len().min(OPUS_ENCODER_FRAME_SIZE);
            let mut chunk: Vec<f32> = self.out_pcm.drain(..take).collect();
            chunk.resize(OPUS_ENCODER_FRAME_SIZE, 0.0);
            self.total_data += chunk.len();
            let size = self.encoder.encode_float(&chunk, &mut self.opus_buf)?;
            let packet = self.opus_buf[..size].to_vec();
            let absgp = self.granule_48k(self.total_data);
            if absgp >= end_granule {
                // RFC 3533 section 6 and RFC 7845 section 3: the last page sets the
                // end-of-stream flag. RFC 7845 section 4.5: its granule position trims less than
                // one frame, and stays above the previous page's one since the loop did not stop
                // there.
                self.pw.write_packet(
                    packet,
                    42,
                    ogg::PacketWriteEndInfo::EndStream,
                    end_granule,
                )?;
                return Ok(std::mem::take(self.pw.inner_mut()));
            }
            self.pw.write_packet(packet, 42, ogg::PacketWriteEndInfo::EndPage, absgp)?;
        }
    }

    /// Converts a number of samples at the input sample rate to 48 kHz units, the rate of Ogg
    /// Opus granule positions (RFC 7845 section 4).
    fn granule_48k(&self, samples: usize) -> u64 {
        samples as u64 * 48_000 / self.sample_rate as u64
    }
}

pub struct AsyncDecoder {
    pr_ogg: ogg::reading::async_api::PacketReader<tokio::io::DuplexStream>,
    decoder: opus2::Decoder,
    pcm_buf: Vec<f32>,
    size_in_buf: usize,
    flush_every_n_samples: usize,
}

pub type Sender = tokio::sync::mpsc::UnboundedSender<Vec<u8>>;

impl AsyncDecoder {
    pub fn new(sample_rate: usize, flush_every_n_samples: usize) -> Result<(Self, Sender)> {
        use tokio::io::AsyncWriteExt;

        let pcm_buf = vec![0f32; flush_every_n_samples + sample_rate * 5];
        let (mut tx_tokio, rx_tokio) = tokio::io::duplex(100_000);
        let (tx_sync, mut rx_sync) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
        let pr_ogg = ogg::reading::async_api::PacketReader::new(rx_tokio);
        let decoder = opus2::Decoder::new(sample_rate as u32, opus2::Channels::Mono)?;
        tokio::task::spawn(async move {
            // It is important to use a tokio mpsc channel here to avoid starving the other
            // threads.
            while let Some(data) = rx_sync.recv().await {
                tx_tokio.write_all(&data).await?;
            }
            Ok::<_, crate::Error>(())
        });
        let s = Self { pr_ogg, decoder, pcm_buf, size_in_buf: 0, flush_every_n_samples };
        Ok((s, tx_sync))
    }

    pub async fn read(&mut self) -> Result<Option<&[f32]>> {
        use futures_util::StreamExt;

        loop {
            let packet = match self.pr_ogg.next().await {
                None => return Ok(None),
                Some(v) => v?,
            };
            if packet.data.starts_with(b"OpusHead") || packet.data.starts_with(b"OpusTags") {
                continue;
            }
            let read_size = self.decoder.decode_float(
                &packet.data,
                &mut self.pcm_buf[self.size_in_buf..],
                /* Forward Error Correction */ false,
            )?;
            self.size_in_buf += read_size;
            // flush the data every half timestep
            if self.size_in_buf >= self.flush_every_n_samples {
                let size_in_buf = self.size_in_buf;
                self.size_in_buf = 0;
                return Ok(Some(&self.pcm_buf[..size_in_buf]));
            }
        }
    }
}

pub struct Decoder {
    pr_ogg: crate::ogg_pager::PacketReader,
    decoder: opus2::Decoder,
    pcm_buf: Vec<f32>,
    size_in_buf: usize,
    flush_every_n_samples: usize,
}

impl Decoder {
    pub fn new(sample_rate: usize, flush_every_n_samples: usize) -> Result<Self> {
        let pcm_buf = vec![0f32; flush_every_n_samples + sample_rate * 5];
        let pr_ogg = crate::ogg_pager::PacketReader::new();
        let decoder = opus2::Decoder::new(sample_rate as u32, opus2::Channels::Mono)?;
        let s = Self { pr_ogg, decoder, pcm_buf, size_in_buf: 0, flush_every_n_samples };
        Ok(s)
    }

    pub fn decode(&mut self, data: &[u8]) -> Result<Option<&[f32]>> {
        self.pr_ogg.append_bytes(data);
        while let Some(packet) = self.pr_ogg.next()? {
            if packet.starts_with(b"OpusHead") || packet.starts_with(b"OpusTags") {
                continue;
            }
            let read_size = self.decoder.decode_float(
                &packet,
                &mut self.pcm_buf[self.size_in_buf..],
                /* Forward Error Correction */ false,
            )?;
            self.size_in_buf += read_size;
        }
        let pcm = if self.size_in_buf >= self.flush_every_n_samples {
            let size_in_buf = self.size_in_buf;
            self.size_in_buf = 0;
            Some(&self.pcm_buf[..size_in_buf])
        } else {
            None
        };
        Ok(pcm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // `OpusHead` is read straight from the bytes of the 19-byte ID header (RFC 7845 section
    // 5.1), so it must have exactly that size.
    const _: () = assert!(std::mem::size_of::<OpusHead>() == 19);

    // OpusHead fields are little-endian (RFC 7845 section 5.1), independent of the host. Both
    // the decoding used on this host and the field-by-field one used on big-endian hosts are
    // checked.
    // https://www.rfc-editor.org/info/rfc7845/#section-5.1
    #[test]
    fn opus_head_is_decoded_as_little_endian() -> Result<()> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"OpusHead");
        bytes.extend_from_slice(&[1, 2]);
        bytes.extend_from_slice(&[0x02, 0x01]); // pre_skip
        bytes.extend_from_slice(&[0x44, 0x33, 0x22, 0x11]); // sample_rate
        bytes.extend_from_slice(&[0xfe, 0xff]); // output_gain = -2
        bytes.push(0);
        for head in [
            OpusHead::from_slice(&bytes)?,
            OpusHead::parse_le(bytes.as_slice().try_into().unwrap()),
        ] {
            assert_eq!(&head.magic_signature, b"OpusHead");
            assert_eq!({ head.pre_skip }, 0x0102);
            assert_eq!({ head.sample_rate }, 0x11223344);
            assert_eq!({ head.output_gain }, -2);
            assert_eq!(head.channel_count, 2);
        }
        Ok(())
    }

    #[test]
    fn opus_tags() -> Result<()> {
        let tags = [("TITLE", "Hello"), ("ARTIST", "Kyutai")];
        let encoder = Encoder::new_with_tags(24000, &tags)?;
        let mut reader = ogg::PacketReader::new(std::io::Cursor::new(encoder.header_data()));
        let head = reader.read_packet_expected()?;
        assert!(head.data.starts_with(b"OpusHead"));
        let packet = reader.read_packet_expected()?.data;
        let mut expected = b"OpusTags".to_vec();
        expected.extend_from_slice(&11u32.to_le_bytes());
        expected.extend_from_slice(b"KyutaiMoshi");
        expected.extend_from_slice(&2u32.to_le_bytes());
        expected.extend_from_slice(&11u32.to_le_bytes());
        expected.extend_from_slice(b"TITLE=Hello");
        expected.extend_from_slice(&13u32.to_le_bytes());
        expected.extend_from_slice(b"ARTIST=Kyutai");
        assert_eq!(packet, expected);
        // Without tags, the comment header is left empty.
        let encoder = Encoder::new(24000)?;
        let mut reader = ogg::PacketReader::new(std::io::Cursor::new(encoder.header_data()));
        reader.read_packet_expected()?;
        assert_eq!(reader.read_packet_expected()?.data.len(), 8 + 4 + 11 + 4);
        Ok(())
    }

    /// Input rates exercised by the end-of-stream tests: the 48 kHz granule rate and a lower one,
    /// where granule positions are scaled.
    const SAMPLE_RATES: [usize; 2] = [24_000, 48_000];

    /// An input length that is not a multiple of the frame size, so `finish` has a partial frame
    /// to pad.
    const INPUT_LEN: usize = 10 * OPUS_ENCODER_FRAME_SIZE + 437;

    /// Encodes `len` samples of a 440 Hz sine, fed in chunks that do not align with frames, and
    /// returns the whole stream: headers, pages from `encode_page`, then pages from `finish`.
    fn encode_sine(sample_rate: usize, len: usize) -> Result<Vec<u8>> {
        let pcm: Vec<f32> = (0..len)
            .map(|i| (i as f32 * 440. * std::f32::consts::TAU / sample_rate as f32).sin() * 0.5)
            .collect();
        let mut encoder = Encoder::new(sample_rate)?;
        let mut stream = encoder.header_data().to_vec();
        for chunk in pcm.chunks(700) {
            stream.extend(encoder.encode_page(chunk)?);
        }
        stream.extend(encoder.finish()?);
        Ok(stream)
    }

    /// The headers of every page in `stream`, in order.
    fn page_headers(stream: &[u8]) -> Result<Vec<crate::ogg_pager::OggHeader>> {
        let mut reader = crate::ogg_pager::PageReader::new();
        reader.append_bytes(stream);
        let mut headers = Vec::new();
        while let Some(page) = reader.next()? {
            headers.push(page.header);
        }
        Ok(headers)
    }

    /// The ID header and the audio packets of `stream`.
    fn opus_packets(stream: &[u8]) -> Result<(OpusHead, Vec<Vec<u8>>)> {
        let mut reader = crate::ogg_pager::PacketReader::new();
        reader.append_bytes(stream);
        let head = OpusHead::from_slice(&reader.next()?.expect("missing ID header"))?;
        let tags = reader.next()?.expect("missing comment header");
        assert!(tags.starts_with(b"OpusTags"));
        let mut packets = Vec::new();
        while let Some(packet) = reader.next()? {
            packets.push(packet);
        }
        Ok((head, packets))
    }

    // RFC 3533 section 6 and RFC 7845 section 3: a finished stream ends with a page carrying the
    // end-of-stream flag, and no earlier page carries it. This holds even when no audio was
    // encoded, so players can tell a complete stream from a truncated one.
    #[test]
    fn finish_sets_end_of_stream_on_last_page_only() -> Result<()> {
        for sample_rate in SAMPLE_RATES {
            for len in [INPUT_LEN, 0] {
                let headers = page_headers(&encode_sine(sample_rate, len)?)?;
                let (last, rest) = headers.split_last().expect("empty stream");
                assert!(last.is_end_of_stream(), "{sample_rate} Hz, {len} samples");
                assert!(rest.iter().all(|h| !h.is_end_of_stream()), "{sample_rate} Hz, {len}");
            }
        }
        Ok(())
    }

    // RFC 7845 section 4.5: the last page's granule position is the pre-skip plus the input
    // length in 48 kHz units, so decoders trim exactly the padding, and it stays above the
    // previous page's granule position, as granule positions never decrease.
    #[test]
    fn finish_granule_position_trims_to_input_length() -> Result<()> {
        for sample_rate in SAMPLE_RATES {
            let stream = encode_sine(sample_rate, INPUT_LEN)?;
            let (head, _) = opus_packets(&stream)?;
            let headers = page_headers(&stream)?;
            let granules: Vec<u64> = headers.iter().map(|h| h.granule_position).collect();
            let expected = u64::from(head.pre_skip) + (INPUT_LEN * 48_000 / sample_rate) as u64;
            assert_eq!(granules.last(), Some(&expected), "{sample_rate} Hz");
            let audio = &granules[2..];
            assert!(audio.windows(2).all(|w| w[0] < w[1]), "{sample_rate} Hz: {audio:?}");
        }
        Ok(())
    }

    // No input sample is lost: the packets decode to at least as many 48 kHz samples as the last
    // granule position claims, so after dropping the pre-skip and trimming the end a decoder
    // still outputs the whole input. The padding past the input is less than one frame.
    #[test]
    fn finish_keeps_all_input_samples() -> Result<()> {
        for sample_rate in SAMPLE_RATES {
            let stream = encode_sine(sample_rate, INPUT_LEN)?;
            let (head, packets) = opus_packets(&stream)?;
            let end_granule = page_headers(&stream)?.last().unwrap().granule_position;
            let mut decoder = opus2::Decoder::new(48_000, opus2::Channels::Mono)?;
            let mut pcm = vec![0f32; 5760];
            let mut decoded = 0u64;
            for packet in &packets {
                decoded += decoder.decode_float(packet, &mut pcm, false)? as u64;
            }
            let frame_48k = (OPUS_ENCODER_FRAME_SIZE * 48_000 / sample_rate) as u64;
            assert!(decoded >= end_granule, "{sample_rate} Hz: {decoded} < {end_granule}");
            assert!(decoded - end_granule < frame_48k, "{sample_rate} Hz: {decoded}");
            let trimmed = end_granule - u64::from(head.pre_skip);
            assert_eq!(trimmed, (INPUT_LEN * 48_000 / sample_rate) as u64, "{sample_rate} Hz");
        }
        Ok(())
    }
}
