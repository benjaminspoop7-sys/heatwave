//! The title's character network phase, with its card work made in two dispatches a job
//! (`larp_gpu::char_graph`), with `LARP_CHARGRAPH_FUSE=1` alone.
//!
//! Off since 1.2.1: with a second main character on the screen one wait of the card's took 22 ms a frame for 2,
//! from the second its model was bound, in three drives of three (33 ms a frame to 41-58); with this off the same
//! place held 33 ms with the card 70 to 90% busy (2026-12-26, RX 6650 XT). A job takes about 1 ms by itself
//! (`what_the_two_dispatches_take`), so what the card waits for is not known.
//!
//! From larp-more-better 0.9.0 (GPL-3.0-or-later). The phase's recording job names its function (title+0xD3AC60):
//! [`claim`] puts [`phase`] in its place, the same calls in the same order, but the one that records the network's
//! steps, title+0x4E7F410. That one takes whether to record for the compute queue; made here the jobs always go
//! into the thread's graphics list, as the title does with that argument 0, and it is told so the same way. A
//! phase with any job that is not ours is the title's whole.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use larp_hle::char_graph::{self as fused, Found, JOBS, Job, Key, Model, Range, Slot};

const CALLBACK: usize = 0xd3_ac60;
const JOB_BANKS: usize = 0x98f_c320;
const JOB_BANK_BYTES: usize = 0x1_a000;
const JOB_BYTES: usize = 0x68;
const JOB_COUNTS: usize = 0x993_0320;
const JOB_WRITER: usize = 0x993_032c;
const RUNNING_BANK: usize = 0x993_0330;
const RUNNING_COUNT: usize = 0x993_0334;
const RUNNING_ASYNC: usize = 0x993_0500;
const WEIGHT_SLOTS: usize = 0x98f_b700;
const WEIGHT_SLOT_BYTES: usize = 0x30;
const WEIGHT_SLOTS_MOST: u32 = 0x40;
const WEIGHTS_A_JOB: usize = 4;
const VIEW_TRANSITIONS: usize = 0x3ef_c9f0;
const CONTEXT: usize = 0x12a8;
const PROGRAM_MOST: usize = 1 << 16;
const HALVES: u32 = 0x7_0007;

/// The title's image, once its build is known to be the one the numbers above are of.
static BASE: OnceLock<usize> = OnceLock::new();

fn on(value: Option<&str>) -> bool {
    value.map(str::trim).is_some_and(|value| ["1", "on", "true", "yes"].iter().any(|on| value.eq_ignore_ascii_case(on)))
}

/// The heads of the functions whose place is taken or that are called with arguments of ours.
const HEADS: [(usize, &[u8]); 2] = [
    (0xd3_ac70, &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38, 0xba, 0x24, 0x00, 0x00, 0x00]),
    (0x4e7_f410, &[0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28]),
];

/// Before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    if !on(std::env::var("LARP_CHARGRAPH_FUSE").ok().as_deref()) {
        tracing::info!("character network: the title's own (LARP_CHARGRAPH_FUSE=1: in two dispatches)");
        return;
    }
    // (The addresses are of the build that has a recording job queue of ours.)
    if larp_game::hooks::hooks(blake3_hex).and_then(|h| h.phase_queue).is_none() {
        return;
    }
    // SAFETY: the image is mapped at `base`, and these places lie in its code.
    let right = HEADS.iter().all(|&(at, head)| unsafe { std::slice::from_raw_parts((base + at) as *const u8, head.len()) } == head);
    if right {
        let _ = BASE.set(base);
    } else {
        tracing::warn!("character network: the title's code is not as known; its own is used");
    }
}

unsafe fn read<T: Copy>(at: usize) -> T {
    // SAFETY: the caller's.
    unsafe { (at as *const T).read_unaligned() }
}

unsafe fn write<T>(at: usize, value: T) {
    // SAFETY: the caller's.
    unsafe { (at as *mut T).write_unaligned(value) }
}

/// A recording job this thread is about to run: the network's phase gets [`phase`] for its function.
///
/// # Safety
/// `job` is the job the title's recording thread took.
pub(crate) unsafe fn claim(job: usize) {
    let Some(&base) = BASE.get() else { return };
    if job != 0 {
        // SAFETY: a job names its phase.
        unsafe { claim_record(read(job), base + CALLBACK) }
    }
}

unsafe fn claim_record(record: usize, callback: usize) {
    // SAFETY: the caller's: a live phase, or 0.
    unsafe {
        if record != 0 && read::<usize>(record + 8) == callback {
            write(record + 8, phase as extern "system" fn(usize) as usize);
        }
    }
}

macro_rules! title {
    ($base:expr, $rva:literal, ($($kind:ty),*) $(-> $result:ty)?, $($argument:expr),*) => {
        std::mem::transmute::<usize, unsafe extern "system" fn($($kind),*) $(-> $result)?>($base + $rva)($($argument),*)
    };
}

/// Title+0xD3AC60, call for call.
extern "system" fn phase(this: usize) {
    let Some(&base) = BASE.get() else { std::process::abort() };
    let Some(tls) = larp_loader::title_tls_block() else {
        return unsafe { title!(base, 0xd3_ac60, (usize), this) };
    };
    // SAFETY: the calls of the function this stands for, with its arguments.
    unsafe {
        title!(base, 0x36_9a80, (usize, u32, u8), this, 0x24, 1);
        let context: usize = read(tls + CONTEXT);
        title!(base, 0x500_3ee0, (usize), this + 0x780);
        title!(base, 0x36_9a50, (usize, u32), read(tls + CONTEXT), 0x15);
        if read::<u8>(base + 0x852_84b4) == 0 {
            title!(base, 0x52d_22e0, (usize, u32), context, 0xf);
            let view = read::<i32>(base + 0xa21_0d14) as isize as usize;
            let scale: f32 = read((base + 0x918_8cd0 + 0x228).wrapping_add(view.wrapping_mul(0x1_1e50)));
            title!(base, 0x28f_9850, (f32), scale);
            title!(base, 0x4fa_7ab0, (usize), context);
            write(base + 0x852_84b4, 1u8);
        }
        let texture = title!(base, 0x50c_c950, () -> usize,);
        if read::<u16>(texture + 0x12).wrapping_sub(1) < read::<u16>(base + 0xa94_3ab8) {
            let view: usize = read(texture + 0x28);
            let mut range = [0u16; 4];
            range[..3].copy_from_slice(&read::<[u16; 3]>(view + 0x12));
            let list: usize = read(tls + CONTEXT);
            write(list + 0x1_21a4, 1u8);
            title!(base, 0x4db_ce00, (usize, usize, usize, *const u16, u16), list, 0, texture, range.as_ptr(), 0x103);
        }
        title!(base, 0x10_25a0, (),);
        title!(base, 0x3c_9760, (u32), 0);
        title!(base, 0x249_d0f0, (u8, usize, u32), 1, context, 0x6555_5136);
        let asynchronous = title!(base, 0x1f9_1a10, () -> u8,);
        graph(base, tls, asynchronous);
        title!(base, 0x249_d1a0, (usize, u32), context, 0x6555_5136);
        let view = read::<i32>(base + 0xa21_0d14) as isize as usize;
        title!(base, 0x500_3f30, (usize, u8), (base + 0xa94_bbb0).wrapping_add(view.wrapping_mul(0x730)), 1);
        title!(base, 0x545_bfa0, (),);
        title!(base, 0x337_c5d0, (),);
        title!(base, 0x52d_22e0, (usize, u32), context, 1);
        title!(base, 0x35d_6320, (u32), 0);
        title!(base, 0x4fa_7ab0, (usize), context);
        title!(base, 0x121_7ca0, (),);
        title!(base, 0x1d2_6950, (),);
        title!(base, 0x25e_4f60, (),);
        title!(base, 0x39e_a440, (),);
        title!(base, 0x338_2da0, (),);
        title!(base, 0xcf_d9e0, (),);
        title!(base, 0x117_07d0, (),);
        title!(base, 0x11_f840, (),);
        title!(base, 0xb5_c790, (),);
        title!(base, 0x32a_f080, (),);
        title!(base, 0x500_4160, (),);
    }
}

/// Phases by how much of them was made here (none, some, all), and those of the first the title recorded for its
/// compute queue.
static PHASES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

unsafe fn graph(base: usize, tls: usize, asynchronous: u8) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::info!(compute_queue = asynchronous != 0, "character network: the title's first phase of it");
    }
    // SAFETY: the caller's.
    let made = unsafe { fuse(base, tls) };
    let n = PHASES[made as usize].fetch_add(1, Relaxed) + 1;
    PHASES[3].fetch_add(u64::from(made == Made::None && asynchronous != 0), Relaxed);
    if n >= 256 && n.is_power_of_two() {
        let [none, some, all, compute] = PHASES.each_ref().map(|c| c.load(Relaxed));
        tracing::info!(all, some, none, compute, "character network: phases made in two dispatches a job, in part, and as the title has them");
    }
    // SAFETY: the title's function with its argument.
    match made {
        Made::All => {}
        Made::Some => unsafe { title!(base, 0x4e7_f410, (u8), 0) },
        Made::None => unsafe { title!(base, 0x4e7_f410, (u8), asynchronous) },
    }
}

/// Records the jobs of the bank that runs that are ours, and tells whether that was all of them. The rest are left
/// as they were: the title's function passes over a job that was started. With any of ours made the rest must go
/// into the graphics list too, as the title keeps one note of where a phase's jobs run.
unsafe fn fuse(base: usize, tls: usize) -> Made {
    // SAFETY: the title's tables, which this phase reads on this thread in the function this stands for.
    unsafe {
        fused::keep_live(|index| if index < WEIGHT_SLOTS_MOST { read(weight_slot(base, index) + 0x10) } else { 0 });
        let bank = read::<u32>(base + JOB_WRITER) ^ 1;
        if bank > 1 {
            return Made::None;
        }
        let count: u32 = read(base + JOB_COUNTS + bank as usize * 4);
        let context: usize = read(tls + CONTEXT);
        if count == 0 || count as usize > JOBS || context == 0 || !matches!(read::<u8>(context + 0x1_2295), 1 | 2) {
            return Made::None;
        }
        let first = base + JOB_BANKS + bank as usize * JOB_BANK_BYTES;
        let (jobs, places) = take(base, first, count as usize, |place| resolve(base, place));
        if jobs.is_empty() {
            return Made::None;
        }
        // The title's own start of each job (its transitions, and that it is started), then ours for its steps.
        write(base + RUNNING_ASYNC, 0u8);
        write(base + RUNNING_BANK, bank);
        write(base + RUNNING_COUNT, count);
        let commands = title!(base, 0x4e6_b090, (usize) -> usize, context);
        let banks = base + JOB_BANKS;
        title!(base, 0x8c_f630, (usize, *const usize, usize), context, &raw const banks, base + VIEW_TRANSITIONS);
        let started = places.iter().all(|&place| {
            let (mut scratch, mut small) = (0u32, 0u32);
            title!(base, 0x4e8_9820, (usize, usize, *mut u32, *mut u32) -> u8, commands, place, &raw mut scratch, &raw mut small) != 0
        });
        if !started || !fused::record(open(base, context), &jobs) {
            // As if none had been started: the title's function starts them itself.
            places.iter().for_each(|&place| write(place + 0x64, 0u8));
            return Made::None;
        }
        title!(base, 0x5_75f0, (usize), context);
        if jobs.len() == count as usize { Made::All } else { Made::Some }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Made {
    None,
    Some,
    All,
}

/// The jobs that are ours, and where they lie. Made ahead of all the others and beside each other, so a job that
/// touches what an earlier one reads or writes is left in its place.
unsafe fn take<J>(base: usize, first: usize, count: usize, mut ours: impl FnMut(usize) -> Option<J>) -> (Vec<J>, Vec<usize>) {
    let (mut jobs, mut places) = (Vec::new(), Vec::new());
    let mut earlier: Vec<Spans> = Vec::new();
    for place in (0..count).map(|at| first + at * JOB_BYTES) {
        // SAFETY: a job of the bank that runs.
        unsafe {
            if passed_over(place) {
                continue;
            }
            // (Past a job whose memory cannot be told nothing is ours.)
            let Some(spans) = Spans::of(base, place) else { break };
            if earlier.iter().all(|e| e.apart(&spans))
                && let Some(job) = ours(place)
            {
                jobs.push(job);
                places.push(place);
            }
            earlier.push(spans);
        }
    }
    (jobs, places)
}

/// Whether the title does nothing for the job: no model, started already, or a view missing.
unsafe fn passed_over(job: usize) -> bool {
    // SAFETY: a job of the title's.
    unsafe { read::<usize>(job) == 0 || read::<u8>(job + 0x64) != 0 || read::<usize>(job + 0x10) == 0 || read::<usize>(job + 0x28) == 0 }
}

#[derive(Clone, Copy, Default)]
struct Spans {
    input: Range,
    weights: [Range; WEIGHTS_A_JOB],
    output: Range,
}

impl Spans {
    unsafe fn of(base: usize, job: usize) -> Option<Self> {
        unsafe {
            let model: usize = read(job);
            let used = |view: usize, declared: usize| {
                let mut range = place(view)?;
                let bytes = u64::from(read::<[u32; 2]>(model + declared).into_iter().max()?);
                range.bytes = if bytes == 0 { range.bytes } else { range.bytes.min(bytes) };
                Some(range)
            };
            let mut spans = Self { input: used(job + 0x10, 0x40)?, output: used(job + 0x28, 0x48)?, ..Self::default() };
            let ids: usize = read(model + 0x98);
            let count = read::<u32>(model + 0x60) as usize;
            for (at, weights) in spans.weights.get_mut(..count)?.iter_mut().enumerate() {
                *weights = weights_of(base, (ids != 0).then(|| read(ids + at * 4))?)?.1;
            }
            Some(spans)
        }
    }

    fn apart(&self, other: &Self) -> bool {
        let touches = |output: &Range, job: &Self| {
            job.weights.iter().chain([&job.input, &job.output]).any(|range| range.overlaps(output))
        };
        !touches(&self.output, other) && !touches(&other.output, self)
    }
}

/// The title's open command list of `context`, its pending transitions recorded.
unsafe fn open(base: usize, context: usize) -> usize {
    unsafe {
        title!(base, 0x4e3_4020, (usize), context + 0x1_2780);
        if read::<usize>(context + 0x1_27c8) == 0 {
            title!(base, 0x18_8430, (usize), context + 0x1_2780);
        }
        read(context + 0x1_27c8)
    }
}

unsafe fn place(view: usize) -> Option<Range> {
    unsafe {
        let object: usize = read(view);
        if object == 0 {
            return None;
        }
        let buffer: usize = read(object + 8);
        if buffer == 0 {
            return None;
        }
        let offset = u64::from(read::<u32>(view + 0x10) & 0x3fff_ffff);
        let bytes = u64::from(read::<u32>(buffer + 8)) * u64::from(read::<u16>(buffer + 0xc));
        let address: u64 = read(buffer + 0x18);
        let left = bytes.checked_sub(offset).filter(|left| *left != 0 && address != 0)?;
        Some(Range { address: address + offset, bytes: left })
    }
}

fn weight_slot(base: usize, index: u32) -> usize {
    base + WEIGHT_SLOTS + index as usize * WEIGHT_SLOT_BYTES
}

unsafe fn weights_of(base: usize, index: u32) -> Option<(Slot, Range)> {
    if index >= WEIGHT_SLOTS_MOST {
        return None;
    }
    let slot = weight_slot(base, index);
    // SAFETY: a slot of the title's table.
    let (asset, range) = unsafe { (read(slot + 0x10), place(slot + 0x18)) };
    range.filter(|_| asset != 0).map(|range| (Slot { index, asset }, range))
}

/// The job at `job`, if its model is one of ours. A model seen the first time is bound.
unsafe fn resolve(base: usize, job: usize) -> Option<Job> {
    // SAFETY: a job of the bank that runs.
    unsafe {
        let (input, output) = (place(job + 0x10)?, place(job + 0x28)?);
        let shape = Shape::of(read(job))?;
        let (features, table) = weights_of(base, shape.weights[0])?;
        let (matrices, weights) = weights_of(base, shape.weights[1])?;
        let key = Key { identity: read(shape.program + 0x48), slots: [features, matrices], weights, table };
        match fused::find(&key) {
            Found::Ready(model) => fused::checked(Job { model, input, output }),
            Found::Left => None,
            Found::Unknown => {
                fused::bind(shape.model(key)?);
                None
            }
        }
    }
}

struct Shape {
    features: usize,
    program: usize,
    weights: [u32; 2],
    scratch_bytes: u32,
    input_bytes: u32,
    output_bytes: u32,
}

impl Shape {
    unsafe fn of(model: usize) -> Option<Self> {
        unsafe {
            let nodes = model + 0x10;
            let last: usize = read(nodes + 0x20);
            if last == 0 || read::<usize>(last + 0x20) != 0 {
                return None;
            }
            let [features, program]: [usize; 2] = [read(nodes), read(last)];
            let halves = read::<u32>(model + 0x50) == HALVES;
            if features == 0 || program == 0 || !halves || read::<u32>(model + 0x60) != 2 {
                return None;
            }
            let (scratch, weights): (usize, usize) = (read(model + 0x80), read(model + 0x98));
            if scratch == 0 || weights == 0 || read::<[u32; 2]>(scratch) != [u32::MAX; 2] {
                return None;
            }
            Some(Self {
                features,
                program,
                weights: read(weights),
                scratch_bytes: read(model + 0x54),
                input_bytes: read(model + 0x40),
                output_bytes: read(model + 0x48),
            })
        }
    }

    unsafe fn model(&self, key: Key) -> Option<Model> {
        unsafe {
            Some(Model {
                key,
                features: bytes_of(self.features)?,
                program: bytes_of(self.program)?,
                scratch_halves: self.scratch_bytes as usize / 2,
                inputs: self.input_bytes / 2,
                outputs: self.output_bytes / 2,
            })
        }
    }
}

unsafe fn bytes_of(blob: usize) -> Option<Vec<u8>> {
    unsafe {
        let bytes = read::<u32>(blob + 0x10) as usize;
        let from: usize = read(blob + 0x18);
        (from != 0 && bytes <= PROGRAM_MOST).then(|| std::slice::from_raw_parts(from as *const u8, bytes).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at<T>(held: &T) -> usize {
        std::ptr::from_ref(held) as usize
    }

    #[test]
    fn it_is_off_unless_asked_for() {
        assert!([Some("1"), Some(" on "), Some("TRUE")].into_iter().all(on));
        assert!(![None, Some(""), Some("0"), Some("off")].into_iter().any(on));
    }

    #[test]
    fn only_the_graph_callback_is_taken_over() {
        let mut record = [7usize, 0x1000, 9, 10];
        let place = record.as_mut_ptr() as usize;
        unsafe { claim_record(place, 0x2000) };
        assert_eq!(record, [7, 0x1000, 9, 10]);
        unsafe { claim_record(place, 0x1000) };
        assert_eq!(record, [7, phase as extern "system" fn(usize) as usize, 9, 10]);
        unsafe { claim_record(0, 0x1000) };
    }

    #[test]
    fn a_view_is_the_rest_of_its_buffer_from_its_offset() {
        let mut buffer = [0u64, 100 | 2 << 32, 0, 0x5000];
        let object = [0u64, at(&buffer) as u64];
        let view = |offset: u64| [at(&object) as u64, 0, offset | 0xc000_0000];
        assert_eq!(unsafe { place(at(&view(0))) }, Some(Range { address: 0x5000, bytes: 200 }));
        assert_eq!(unsafe { place(at(&view(64))) }, Some(Range { address: 0x5040, bytes: 136 }));
        assert_eq!(unsafe { place(at(&view(200))) }, None);
        assert_eq!(unsafe { place(at(&view(201))) }, None);
        assert_eq!(unsafe { place(at(&[0u64; 3])) }, None);
        buffer[3] = 0;
        let object = [0u64, at(&buffer) as u64];
        assert_eq!(unsafe { place(at(&[at(&object) as u64, 0, 0])) }, None);
    }

    fn model(node: &[u64; 5], blob: &[u64; 10], ids: &[[u32; 2]; 2]) -> [u32; 56] {
        let mut model = [0u32; 56];
        let mut long = |at: usize, value: usize| {
            model[at / 4] = value as u32;
            model[at / 4 + 1] = (value as u64 >> 32) as u32;
        };
        long(0x10, at(blob));
        long(0x30, at(node));
        long(0x80, at(&ids[0]));
        long(0x98, at(&ids[1]));
        model[0x40 / 4] = 318;
        model[0x48 / 4] = 30_924;
        model[0x50 / 4] = HALVES;
        model[0x54 / 4] = 95_712;
        model[0x60 / 4] = 2;
        model
    }

    #[test]
    fn a_model_of_another_shape_is_left_to_the_title() {
        let code = [1u32, 2, 3];
        let blob = [0u64, 0, 12, at(&code) as u64, 0, 0, 0, 0, 0, 77];
        let node = [at(&blob) as u64, 0, 0, 0, 0];
        let ids = [[u32::MAX; 2], [0, 5]];
        let right = model(&node, &blob, &ids);
        let shape = unsafe { Shape::of(at(&right)) }.unwrap();
        assert_eq!((shape.weights, shape.program, unsafe { read::<u64>(shape.program + 0x48) }), ([0, 5], at(&blob), 77));
        let made = unsafe { shape.model(Key::default()) }.unwrap();
        assert_eq!((made.scratch_halves, made.inputs, made.outputs), (47_856, 159, 15_462));
        assert_eq!(made.program, code.map(u32::to_le_bytes).concat());
        for (word, value) in [(0x60 / 4, 1), (0x50 / 4, 0x7_0006), (0x30 / 4, 0)] {
            let mut other = right;
            other[word] = value;
            if word == 0x30 / 4 {
                other[word + 1] = 0;
            }
            assert!(unsafe { Shape::of(at(&other)) }.is_none(), "word {word}");
        }
        let longer = [at(&blob) as u64, 0, 0, 0, at(&node) as u64];
        assert!(unsafe { Shape::of(at(&model(&longer, &blob, &ids))) }.is_none());
        let shared = [[3, u32::MAX], [0, 5]];
        assert!(unsafe { Shape::of(at(&model(&node, &blob, &shared))) }.is_none());
    }

    const PAGE: u64 = 0x10_0000;

    struct View {
        _buffer: Box<[u64; 4]>,
        object: Box<[u64; 2]>,
    }

    impl View {
        fn new(address: u64, bytes: u64) -> Self {
            let buffer = Box::new([0, bytes / 4 | 4 << 32, 0, address]);
            let object = Box::new([0, at(&*buffer) as u64]);
            Self { _buffer: buffer, object }
        }

        fn from(&self, offset: u64) -> [u64; 3] {
            [at(&*self.object) as u64, 0, offset]
        }
    }

    struct Title {
        image: Vec<u64>,
        shared: View,
        weights: Vec<View>,
        blob: Box<[u64; 10]>,
        node: Box<[u64; 5]>,
        ids: Vec<Box<[[u32; 2]; 2]>>,
        models: Vec<Box<[u32; 56]>>,
        jobs: Vec<[u64; JOB_BYTES / 8]>,
    }

    const CHARACTER: ([u32; 4], u32) = ([318, 320, 30_924, 30_928], 2);
    const SECOND_FAMILY: ([u32; 4], u32) = ([316, 320, 7_722, 7_744], 1);

    impl Title {
        fn new() -> Self {
            let blob = Box::new([0u64, 0, 0, 0, 0, 0, 0, 0, 0, 77]);
            let mut title = Self {
                image: vec![0; (WEIGHT_SLOTS + WEIGHT_SLOTS_MOST as usize * WEIGHT_SLOT_BYTES) / 8],
                shared: View::new(PAGE, PAGE),
                weights: (0..4).map(|slot| View::new((10 + slot) * PAGE, 4096)).collect(),
                node: Box::new([at(&*blob) as u64, 0, 0, 0, 0]),
                blob,
                ids: Vec::new(),
                models: Vec::new(),
                jobs: Vec::new(),
            };
            (0..4).for_each(|slot| title.fill(slot, 0x7000 + slot as u64));
            title
        }

        fn base(&self) -> usize {
            self.image.as_ptr() as usize
        }

        fn fill(&mut self, slot: usize, asset: u64) {
            let place = (WEIGHT_SLOTS + slot * WEIGHT_SLOT_BYTES) / 8;
            self.image[place + 2] = asset;
            self.image[place + 3..place + 6].copy_from_slice(&self.weights[slot].from(0));
        }

        fn job(&mut self, (sizes, count): ([u32; 4], u32), weights: [u32; 2], input: u64, output: u64) {
            self.ids.push(Box::new([[u32::MAX; 2], weights]));
            let mut made = Box::new(model(&self.node, &self.blob, &self.ids[self.ids.len() - 1]));
            for (word, size) in [0x40, 0x44, 0x48, 0x4c].into_iter().zip(sizes) {
                made[word / 4] = size;
            }
            made[0x60 / 4] = count;
            let mut job = [0u64; JOB_BYTES / 8];
            job[0] = at(&*made) as u64;
            job[2..5].copy_from_slice(&self.shared.from(input));
            job[5..8].copy_from_slice(&self.shared.from(output));
            self.models.push(made);
            self.jobs.push(job);
        }

        fn taken(&self) -> Vec<usize> {
            let first = self.jobs.as_ptr() as usize;
            let shape = |place| unsafe { Shape::of(read(place)) }.map(|_| ());
            let (_, places) = unsafe { take(self.base(), first, self.jobs.len(), shape) };
            places.iter().map(|place| (place - first) / JOB_BYTES).collect()
        }
    }

    #[test]
    fn jobs_packed_into_one_buffer_are_all_taken_beside_a_job_of_the_second_family() {
        let mut title = Title::new();
        title.job(CHARACTER, [0, 1], 0x8_0000, 0);
        title.job(SECOND_FAMILY, [2, 0], 0x8_0140, 30_928);
        title.job(CHARACTER, [0, 1], 0x8_0280, 38_672);
        assert_eq!(title.taken(), [0, 2]);
        title.jobs.rotate_left(1);
        assert_eq!(title.taken(), [1, 2], "a job of the second family ahead of both");
    }

    #[test]
    fn a_job_that_touches_an_earlier_job_is_left_in_its_place() {
        let far = 0x4_0000;
        for (name, input, output, first, second) in [
            ("both write the same bytes", 0x8_0280, 30_000, CHARACTER, CHARACTER),
            ("reads what the earlier one writes", 30_600, far, CHARACTER, CHARACTER),
            ("writes what the earlier one reads", 0x8_0280, 0x8_0000 - 30_000, CHARACTER, CHARACTER),
            ("writes over an unfused job's output", 0x8_0280, 7_000, SECOND_FAMILY, CHARACTER),
            ("reads an unfused job's output", 7_000, far, SECOND_FAMILY, CHARACTER),
            ("writes over an unfused job's input", 0x8_0280, 0x8_0000 - 30_000, SECOND_FAMILY, CHARACTER),
        ] {
            let mut title = Title::new();
            title.job(first, [2, 3], 0x8_0000, 0);
            title.job(second, [0, 1], input, output);
            title.job(CHARACTER, [0, 1], 0x8_0800, 0x9_0000);
            let earlier = usize::from(first == SECOND_FAMILY);
            assert_eq!(title.taken(), [0, 2][earlier..], "{name}");
        }
    }

    #[test]
    fn a_job_that_writes_an_unfused_jobs_weights_is_left_in_its_place() {
        let mut title = Title::new();
        title.weights[2] = View::new(PAGE + 0x100, 4096);
        title.fill(2, 0x7002);
        title.job(SECOND_FAMILY, [2, 0], 0x8_0000, 0x4_0000);
        title.job(CHARACTER, [0, 1], 0x8_0280, 0);
        assert!(title.taken().is_empty());
    }

    #[test]
    fn nothing_is_taken_past_a_job_whose_buffers_cannot_be_told() {
        for (job, weights) in [(SECOND_FAMILY, 64), ((SECOND_FAMILY.0, WEIGHTS_A_JOB as u32 + 1), 2)] {
            let mut title = Title::new();
            title.job(CHARACTER, [0, 1], 0x8_0000, 0);
            title.job(job, [weights, 0], 0x8_0140, 0x4_0000);
            title.job(CHARACTER, [0, 1], 0x8_0280, 0x5_0000);
            assert_eq!(title.taken(), [0]);
        }
    }

    #[test]
    fn a_job_the_title_passes_over_holds_nothing_back() {
        let mut title = Title::new();
        for _ in 0..4 {
            title.job(CHARACTER, [0, 1], 0x8_0000, 0);
        }
        title.jobs[0][0] = 0;
        title.jobs[1][0x64 / 8] = 1 << 32;
        title.jobs[2][0x28 / 8] = 0;
        assert_eq!([0, 1, 2, 3].map(|job| unsafe { passed_over(at(&title.jobs[job])) }), [true, true, true, false]);
        assert_eq!(title.taken(), [3]);
    }

    #[test]
    fn weights_are_named_by_their_slot_and_its_asset() {
        let mut title = Title::new();
        let slot = |title: &Title, index| unsafe { weights_of(title.base(), index) };
        assert_eq!(slot(&title, 1), Some((Slot { index: 1, asset: 0x7001 }, Range { address: 11 * PAGE, bytes: 4096 })));
        assert_eq!([64, u32::MAX].map(|index| slot(&title, index)), [None, None]);
        title.fill(1, 0);
        assert_eq!(slot(&title, 1), None);
    }
}
