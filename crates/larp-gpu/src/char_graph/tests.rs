use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use super::plan::{self, Features, Step};
use super::{Job, Key, Known, Model, Pipelines, Range, Slot, Stage, WIDE_GROUP};

const SMALL: u32 = 440;
const GATHERED: [u32; 8] = [52, 56, 52, 56, 52, 56, 56, 57];
const WIDTHS: [u32; 8] = [1932, 1932, 1932, 1932, 1932, 1932, 1932, 1938];
const OUTPUTS: u32 = 15_462;
const OUTPUT_IDS: u32 = 1760;
const HEADER: usize = 40;
const INPUTS: usize = 159;
const CONSTANTS: usize = 35;

struct Sizes {
    encode: [u32; 8],
    side: [u32; 8],
    joined: [u32; 4],
    joined_side: [u32; 4],
    deep: [u32; 2],
    turn: [u32; 2],
}

const MODELS: [Sizes; 2] = [
    Sizes {
        encode: [40, 56, 40, 48, 40, 36, 52, 48],
        side: [80, 128, 116, 108, 64, 44, 52, 60],
        joined: [76, 60, 56, 96],
        joined_side: [120, 112, 60, 40],
        deep: [56, 120],
        turn: [48, 120],
    },
    Sizes {
        encode: [32, 44, 40, 52, 44, 40, 40, 48],
        side: [104, 128, 64, 84, 76, 52, 60, 52],
        joined: [40, 72, 68, 76],
        joined_side: [76, 120, 52, 52],
        deep: [44, 108],
        turn: [40, 112],
    },
];

struct Assembler {
    steps: Vec<(u8, Step)>,
    scratch: u32,
    weights: u32,
}

impl Assembler {
    fn room(&mut self, count: u32) -> u32 {
        let at = self.scratch;
        self.scratch = (at + count).next_multiple_of(8);
        at
    }

    fn push(&mut self, level: u8, step: Step) {
        self.steps.push((level, step));
    }

    fn slices(&mut self, level: u8, source: u32, width: u32, parts: &[(u32, u32)]) -> Vec<u32> {
        parts
            .iter()
            .map(|&(start, count)| {
                let target = self.room(count);
                self.push(level, Step::Slice { target, source, width, start, count });
                target
            })
            .collect()
    }

    fn products(&mut self, level: u8, near: bool, parts: &[(u32, u32, u32)]) -> Vec<u32> {
        parts
            .iter()
            .map(|&(source, inputs, outputs)| {
                let target = self.room(outputs);
                let weights = self.weights;
                self.weights = (weights + inputs * outputs * 2).next_multiple_of(16);
                self.push(level, Step::Product { target, source, weights, inputs, outputs, near });
                target
            })
            .collect()
    }

    fn joins(&mut self, level: u8, sources: &[u32], counts: &[u32]) -> Vec<u32> {
        (0..counts.len() / 2)
            .map(|i| {
                let counts = [counts[i * 2], counts[i * 2 + 1]];
                let target = self.room(counts[0] + counts[1]);
                self.push(level, Step::Join { target, first: sources[i * 2], second: sources[i * 2 + 1], counts });
                target
            })
            .collect()
    }

    fn moves(&mut self, level: u8, add: bool, parts: &[(u32, u32, u32, u32)]) {
        for &(target, source, start, count) in parts {
            self.push(level, Step::Move { target, source, start, count, add });
        }
    }

    fn program(&self) -> Vec<u8> {
        let words = self.steps.iter().flat_map(|(level, step)| step.words(*level)).chain([0]);
        words.flat_map(u32::to_le_bytes).collect()
    }
}

struct Example {
    program: Vec<u8>,
    steps: Vec<Step>,
    scratch: usize,
    weight_bytes: usize,
}

fn starts(counts: &[u32]) -> Vec<(u32, u32)> {
    counts
        .iter()
        .scan(0, |at, &count| {
            *at += count;
            Some((*at - count, count))
        })
        .collect()
}

fn zipped(sources: &[u32], inputs: &[u32], outputs: &[u32]) -> Vec<(u32, u32, u32)> {
    sources.iter().zip(inputs).zip(outputs).map(|((&source, &inputs), &outputs)| (source, inputs, outputs)).collect()
}

fn paired(counts: &[u32]) -> Vec<u32> {
    counts.chunks_exact(2).map(|pair| pair[0] + pair[1]).collect()
}

fn twins(counts: &[u32]) -> Vec<u32> {
    (0..counts.len()).map(|i| counts[i ^ 1]).collect()
}

fn assemble(sizes: &Sizes) -> Example {
    let gathered: u32 = GATHERED.iter().sum();
    let table_end = OUTPUT_IDS + OUTPUTS * 4;
    let mut a = Assembler { steps: Vec::new(), scratch: OUTPUTS.next_multiple_of(8), weights: table_end.next_multiple_of(16) };
    let clamped = a.room(SMALL);
    a.push(0, Step::Clamp { target: clamped, count: SMALL });
    a.push(0, Step::Clear { count: OUTPUTS.next_multiple_of(8) });
    let inputs = a.room(gathered);
    a.push(1, Step::Gather { target: inputs, source: clamped, ids: 0, count: gathered, last: false });
    let slices = a.slices(2, inputs, gathered, &[starts(&GATHERED), starts(&GATHERED)].concat());
    let encode = a.products(3, false, &zipped(&slices[..8], &GATHERED, &sizes.encode));
    let skip = a.products(3, false, &zipped(&slices[8..], &GATHERED, &WIDTHS));
    let pairs = a.joins(4, &encode, &sizes.encode);
    let side = a.products(4, false, &zipped(&encode, &sizes.encode, &sizes.side));
    let joined = a.products(5, false, &zipped(&pairs, &paired(&sizes.encode), &sizes.joined));
    let pairs = a.joins(6, &joined, &sizes.joined);
    let joined_side = a.products(6, false, &zipped(&joined, &sizes.joined, &sizes.joined_side));
    let deep = a.products(7, false, &zipped(&pairs, &paired(&sizes.joined), &sizes.deep));
    a.joins(8, &deep, &sizes.deep);
    let turn = a.products(8, false, &zipped(&deep, &sizes.deep, &sizes.turn));

    let quarters = [0, 3864, 7728, 11_592];
    let eighths: Vec<u32> = (0..8).map(|i| i * 1932).collect();
    a.moves(9, true, &[(7728, turn[0], 0, sizes.turn[0]), (0, turn[1], 0, sizes.turn[1])]);
    let risen = twins(&sizes.turn);
    let sources = a.slices(10, 0, OUTPUTS, &[(0, risen[0]), (7728, risen[1])]);
    let spread = twins(&sizes.joined_side);
    let rise = a.products(11, true, &zipped(&sources, &risen, &paired(&spread)));
    let parts = |sources: &[u32], counts: &[u32], targets: &[u32]| -> Vec<(u32, u32, u32, u32)> {
        let start = |i: usize| if i.is_multiple_of(2) { 0 } else { counts[i - 1] };
        (0..counts.len()).map(|i| (targets[i], sources[i / 2], start(i), counts[i])).collect()
    };
    a.moves(12, false, &parts(&rise, &spread, &quarters));
    let crossed: Vec<_> = (0..4).map(|i| (quarters[i ^ 1], joined_side[i], 0, sizes.joined_side[i])).collect();
    a.moves(13, true, &crossed);
    let ranges: Vec<_> = quarters.iter().copied().zip(spread.iter().copied()).collect();
    let sources = a.slices(14, 0, OUTPUTS, &ranges);
    let expand = twins(&sizes.side);
    let widened = a.products(15, true, &zipped(&sources, &spread, &paired(&expand)));
    a.moves(16, false, &parts(&widened, &expand, &eighths));
    let crossed: Vec<_> = (0..8).map(|i| (eighths[i ^ 1], side[i], 0, sizes.side[i])).collect();
    a.moves(17, true, &crossed);
    let ranges: Vec<_> = eighths.iter().copied().zip(expand.iter().copied()).collect();
    let sources = a.slices(18, 0, OUTPUTS, &ranges);
    let wide = a.products(19, true, &zipped(&sources, &expand, &WIDTHS));
    let whole = |sources: &[u32]| -> Vec<_> { (0..8).map(|i| (eighths[i], sources[i], 0, WIDTHS[i])).collect() };
    a.moves(20, false, &whole(&wide));
    a.moves(21, true, &whole(&skip));
    a.push(22, Step::Gather { target: 0, source: 0, ids: OUTPUT_IDS, count: OUTPUTS, last: true });
    Example {
        program: a.program(),
        steps: a.steps.iter().map(|(_, step)| *step).collect(),
        scratch: a.scratch as usize,
        weight_bytes: a.weights as usize,
    }
}

fn to_half(value: f32) -> u16 {
    rounded(f64::from(value))
}

fn rounded(value: f64) -> u16 {
    let sign = if value.is_sign_negative() { 0x8000 } else { 0 };
    let magnitude = value.abs();
    if value.is_nan() {
        return sign | 0x7e00;
    }
    if magnitude >= 65_520.0 {
        return sign | 0x7c00;
    }
    let exponent = ((magnitude.to_bits() >> 52) as i32 - 1023).max(-14);
    let units = (magnitude / 2f64.powi(exponent - 10)).round_ties_even() as u32;
    sign | ((exponent + 14) as u32 * 1024 + units) as u16
}

fn from_half(half: u16) -> f32 {
    let sign = if half & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exponent, fraction) = (i32::from(half >> 10 & 0x1f), f32::from(half & 0x3ff));
    sign * match exponent {
        0 => fraction * 2f32.powi(-24),
        0x1f if fraction == 0.0 => f32::INFINITY,
        0x1f => f32::NAN,
        _ => (1024.0 + fraction) * 2f32.powi(exponent - 25),
    }
}

fn add(a: u16, b: u16) -> u16 {
    to_half(from_half(a) + from_half(b))
}

fn fused(a: u16, b: u16, c: u16) -> u16 {
    let [a, b, c] = [a, b, c].map(|half| f64::from(from_half(half)));
    rounded(a * b + c)
}

fn quad(v: [u16; 4], m: [u16; 4]) -> u16 {
    let product = |i: usize| to_half(from_half(v[i]) * from_half(m[i]));
    add(fused(v[0], m[0], product(1)), fused(v[2], m[2], product(3)))
}

fn halved(mut parts: Vec<u16>) -> u16 {
    while parts.len() > 1 {
        let (low, high) = parts.split_at(parts.len() / 2);
        parts = low.iter().zip(high).map(|(&a, &b)| add(a, b)).collect();
    }
    parts[0]
}

fn doubled(mut parts: Vec<u16>) -> u16 {
    while parts.len() > 1 {
        parts = parts.chunks_exact(2).map(|pair| add(pair[0], pair[1])).collect();
    }
    parts[0]
}

fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

fn ids(weights: &[u16], at: u32, count: u32) -> Vec<usize> {
    let at = at as usize / 2;
    weights[at..at + count as usize * 2].chunks_exact(2).map(|b| usize::from(b[0]) | usize::from(b[1]) << 16).collect()
}

fn product(vector: &[u16], weights: &[u16], outputs: usize, near: bool) -> Vec<u16> {
    let inputs = vector.len();
    (0..outputs)
        .map(|output| {
            let quads = (0..64)
                .map(|q| {
                    let at = |i: usize| q * 4 + i;
                    let lane = |value: &dyn Fn(usize) -> u16| std::array::from_fn(|i| if at(i) < inputs { value(at(i)) } else { 0 });
                    let weight = |i: usize| weights[if near { output * inputs + i } else { i * outputs + output }];
                    quad(lane(&|i| vector[i]), lane(&weight))
                })
                .collect();
            add(if near { doubled(quads) } else { halved(quads) }, 0)
        })
        .collect()
}

fn follow(steps: &[Step], scratch: usize, small: &[u16], weights: &[u16]) -> Vec<u16> {
    let mut held = vec![0u16; scratch];
    let mut result = Vec::new();
    for step in steps {
        let taken = |at: u32, count: u32| held[at as usize..(at + count) as usize].to_vec();
        let (target, values) = match *step {
            Step::Clamp { target, count } => {
                let clamped = small[..count as usize].iter().map(|&value| to_half(from_half(value).clamp(0.0, 1.0)));
                (target, clamped.collect())
            }
            Step::Clear { count } => (0, vec![0; count as usize]),
            Step::Gather { target, source, ids: at, count, last } => {
                let picked = ids(weights, at, count).into_iter().map(|id| held[source as usize + id]).collect();
                if last {
                    result = picked;
                    continue;
                }
                (target, picked)
            }
            Step::Slice { target, source, start, count, .. } => (target, taken(source + start, count)),
            Step::Product { target, source, weights: at, inputs, outputs, near } => {
                (target, product(&taken(source, inputs), &weights[at as usize / 2..], outputs as usize, near))
            }
            Step::Join { target, first, second, counts } => (target, [taken(first, counts[0]), taken(second, counts[1])].concat()),
            Step::Move { target, source, start, count, add: false } => (target, taken(source + start, count)),
            Step::Move { target, source, start, count, add: true } => {
                let sums = taken(target, count).into_iter().zip(taken(source + start, count)).map(|(a, b)| add(a, b));
                (target, sums.collect())
            }
        };
        held[target as usize..target as usize + values.len()].copy_from_slice(&values);
    }
    result
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    fn below(&mut self, most: usize) -> usize {
        (self.next() % most as u64) as usize
    }

    fn value(&mut self, scale: f32) -> u16 {
        let unit = (self.next() >> 40) as f32 / (1u64 << 24) as f32;
        match self.below(64) {
            0 => 0,
            1 => 0x8000,
            2 => to_half((unit - 0.5) * 1e-6),
            _ => to_half((unit * 2.0 - 1.0) * scale),
        }
    }

    fn order(&mut self, count: usize) -> Vec<u32> {
        let mut order: Vec<u32> = (0..count as u32).collect();
        (1..count).rev().for_each(|i| order.swap(i, self.below(i + 1)));
        order
    }
}

fn weights_of(example: &Example, random: &mut Random) -> Vec<u8> {
    let gathered = GATHERED.iter().sum::<u32>() as usize;
    let mut words: Vec<u16> = (0..example.weight_bytes / 2).map(|_| random.value(0.35)).collect();
    let orders = [(0, random.order(gathered)), (OUTPUT_IDS as usize, random.order(OUTPUTS as usize))];
    for (at, ids) in orders {
        for (i, id) in ids.iter().enumerate() {
            words[at / 2 + i * 2] = *id as u16;
            words[at / 2 + i * 2 + 1] = (*id >> 16) as u16;
        }
    }
    words.into_iter().flat_map(u16::to_le_bytes).collect()
}

#[derive(Clone)]
struct Lane {
    kind: u16,
    target: u16,
    sources: Vec<u16>,
}

fn table_of(inputs: u16, constants: &[u16], passes: &[Vec<Lane>]) -> Vec<u16> {
    let mut table = vec![0u16; HEADER];
    table[..constants.len()].copy_from_slice(constants);
    table.extend([inputs, constants.len() as u16, 32, passes.len() as u16, 0, 0, 0, 0]);
    let programs = 32;
    table.resize(HEADER + 8 + programs, 0);
    for program in 0..programs {
        table[HEADER + 8 + program] = (table.len() - HEADER) as u16;
        table.push(passes.len() as u16);
        for pass in passes {
            let lanes: Vec<&Lane> = pass.iter().skip(program).step_by(programs).collect();
            table.push(lanes.len() as u16);
            for lane in lanes {
                let aligned = (table.len() - HEADER).next_multiple_of(8) + HEADER;
                table.resize(aligned, 0);
                let mut at = vec![lane.kind | lane.target << 8, lane.target >> 8 | 1 << 8, 0];
                let mut put = |i: usize, value: u16| {
                    at.resize(at.len().max(i + 2), 0);
                    at[i] |= value << 8;
                    at[i + 1] |= value >> 8;
                };
                lane.sources.iter().enumerate().for_each(|(i, source)| put(i + 2, *source));
                table.extend(at);
            }
        }
    }
    table.resize(table.len().next_multiple_of(2) + 64, 0);
    table
}

const FIRST_CONSTANT: usize = INPUTS.next_multiple_of(4);
const FIRST_VALUE: usize = FIRST_CONSTANT + CONSTANTS + 1;
const VALUES_A_PASS: usize = 90;

fn feature_passes(random: &mut Random) -> Vec<Vec<Lane>> {
    let mut known: Vec<u16> = (0..INPUTS).chain(FIRST_CONSTANT..FIRST_CONSTANT + CONSTANTS).map(|at| at as u16).collect();
    let mut passes = Vec::new();
    for pass in 0..5 {
        let lanes: Vec<Lane> = (0..VALUES_A_PASS)
            .map(|i| {
                let kind = [3, 4, 5, 6, 8, 9, 10][random.below(7)];
                let mut source = || known[random.below(known.len())];
                let first = source();
                let sources = match kind {
                    6 => vec![first, (FIRST_CONSTANT + i % CONSTANTS) as u16],
                    8 => vec![first],
                    _ => vec![first, source()],
                };
                Lane { kind, target: (FIRST_VALUE + pass * VALUES_A_PASS + i) as u16, sources }
            })
            .collect();
        known.extend(lanes.iter().map(|lane| lane.target));
        passes.push(lanes);
    }
    let taken = (0..SMALL as u16).map(|to| Lane { kind: 2, target: 0, sources: vec![to, known[random.below(known.len())]] });
    passes.push(taken.collect());
    passes
}

fn evaluate(kind: u16, a: u16, b: u16) -> u16 {
    let (x, y) = (from_half(a), from_half(b));
    match kind {
        3 => to_half(x + y),
        4 => to_half(x - y),
        5 => to_half(x * y),
        6 => to_half(x * from_half(to_half(1.0 / y))),
        8 => a ^ 0x8000,
        9 if x == y => a | b,
        10 if x == y => a & b,
        9 => to_half(x.min(y)),
        10 => to_half(x.max(y)),
        _ => unreachable!(),
    }
}

fn small_of(inputs: &[u16], constants: &[u16], passes: &[Vec<Lane>]) -> Vec<u16> {
    let mut held = vec![0u16; FIRST_VALUE + passes.len() * VALUES_A_PASS];
    held[..INPUTS].copy_from_slice(&inputs[..INPUTS]);
    held[FIRST_CONSTANT..FIRST_CONSTANT + CONSTANTS].copy_from_slice(constants);
    let mut small = vec![0u16; SMALL as usize];
    for lane in passes.iter().flatten() {
        let source = |i: usize| held[usize::from(lane.sources[i])];
        if lane.kind == 2 {
            small[usize::from(lane.sources[0])] = source(1);
        } else {
            held[usize::from(lane.target)] = evaluate(lane.kind, source(0), source(lane.sources.len() - 1));
        }
    }
    small
}

fn bytes_of(halves: &[u16]) -> Vec<u8> {
    halves.iter().copied().flat_map(u16::to_le_bytes).collect()
}

struct Card {
    device: ID3D12Device,
}

impl Card {
    fn new() -> Self {
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).unwrap() };
        Self { device: device.unwrap() }
    }

    fn buffer(&self, heap: D3D12_HEAP_TYPE, bytes: usize) -> ID3D12Resource {
        let (flags, state) = match heap {
            D3D12_HEAP_TYPE_UPLOAD => (D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ),
            D3D12_HEAP_TYPE_READBACK => (D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST),
            _ => (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        };
        let description = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        unsafe {
            self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &description, state, None, &mut made).unwrap();
        }
        made.unwrap()
    }

    fn upload(&self, bytes: &[u8]) -> ID3D12Resource {
        let buffer = self.buffer(D3D12_HEAP_TYPE_UPLOAD, bytes.len().next_multiple_of(256));
        let mut to = std::ptr::null_mut();
        unsafe {
            buffer.Map(0, None, Some(&mut to)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), to.cast(), bytes.len());
        }
        buffer
    }

    fn run(&self, plan: &[u8], weights: &[u8], inputs: &[u8], outputs: u32) -> Vec<u16> {
        let pipelines = Pipelines::new(&self.device).unwrap();
        let bytes = (outputs as usize * 2).next_multiple_of(4);
        let [plan, weights, inputs] = [plan, weights, inputs].map(|bytes| self.upload(bytes));
        let trunk = self.buffer(D3D12_HEAP_TYPE_DEFAULT, super::TRUNK_STRIDE as usize);
        let result = self.buffer(D3D12_HEAP_TYPE_DEFAULT, bytes);
        let read = self.buffer(D3D12_HEAP_TYPE_READBACK, bytes);
        unsafe {
            let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pipelines.trunk).unwrap();
            list.SetComputeRootSignature(&pipelines.root);
            list.SetComputeRootConstantBufferView(0, plan.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(1, plan.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, weights.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(3, inputs.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, trunk.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(5, result.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            let mut barrier = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
            list.ResourceBarrier(&[barrier.clone()]);
            list.SetPipelineState(&pipelines.wide);
            list.Dispatch(outputs.div_ceil(WIDE_GROUP), 1, 1);
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Anonymous.Transition = std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: std::mem::transmute_copy(&result),
                Subresource: 0,
                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
            });
            list.ResourceBarrier(&[barrier]);
            list.CopyBufferRegion(&read, 0, &result, 0, bytes as u64);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 {
                assert!(start.elapsed() < std::time::Duration::from_secs(60), "the dispatches did not finish");
                std::thread::yield_now();
            }
        }
        let mut result = halves(&read_back(&read, bytes));
        result.truncate(outputs as usize);
        result
    }
}

fn differences(got: &[u16], want: &[u16]) -> Vec<(usize, u16, u16)> {
    assert_eq!(got.len(), want.len());
    got.iter().zip(want).enumerate().filter(|(_, (got, want))| got != want).map(|(at, (&got, &want))| (at, got, want)).collect()
}

#[test]
fn halves_round_to_nearest_even_and_back() {
    for half in 0..=u16::MAX {
        let value = from_half(half);
        if !value.is_nan() {
            assert_eq!(to_half(value), half);
        }
    }
    assert_eq!(to_half(1.0 + 1.0 / 2048.0), 0x3c00);
    assert_eq!(to_half(1.0 + 3.0 / 2048.0), 0x3c02);
    assert_eq!(to_half(2f32.powi(-25)), 0);
    assert_eq!(to_half(65_519.0), 0x7bff);
}

#[test]
fn a_fused_product_rounds_once() {
    let [a, b, smallest] = [0x3c01, 0x3e00, 0x0001];
    assert_eq!(to_half(from_half(a) * from_half(b)), 0x3e02);
    assert_eq!(to_half(from_half(a) * from_half(b) - from_half(smallest)), 0x3e02);
    assert_eq!(fused(a, b, smallest | 0x8000), 0x3e01);
}

#[test]
fn both_sizes_are_recognised_with_their_dimensions_and_tables() {
    for sizes in &MODELS {
        let example = assemble(sizes);
        let network = plan::recognise(&example.program, example.scratch, example.weight_bytes as u64).unwrap();
        assert_eq!((network.small, network.gathered, network.outputs), (SMALL, 437, OUTPUTS));
        assert_eq!((network.input_ids, network.output_ids), (0, OUTPUT_IDS));
        let shapes: Vec<_> = network.products.iter().map(|product| (product.weights, product.inputs, product.outputs)).collect();
        let want: Vec<_> = example
            .steps
            .iter()
            .filter_map(|step| match *step {
                Step::Product { weights, inputs, outputs, .. } => Some((weights, inputs, outputs)),
                _ => None,
            })
            .collect();
        assert_eq!(shapes.len(), 50);
        assert_eq!(shapes, want);
    }
}

#[test]
fn every_changed_opcode_or_level_is_refused() {
    for sizes in &MODELS {
        let example = assemble(sizes);
        let mut at = 0;
        for step in &example.steps {
            for bit in 0..32 {
                let mut program = example.program.clone();
                program[at + bit / 8] ^= 1 << (bit % 8);
                assert!(plan::recognise(&program, example.scratch, example.weight_bytes as u64).is_none(), "{step:?} bit {bit}");
            }
            at += step.words(0).len() * 4;
        }
        assert_eq!(example.steps.len(), 133);
        assert_eq!(at + 4, example.program.len());
    }
}

fn moved(step: Step) -> Option<Step> {
    Some(match step {
        Step::Gather { target, source, ids, count, last } => Step::Gather { target, source: source + 8, ids, count, last },
        Step::Slice { target, source, width, start, count } => Step::Slice { target, source: source + 8, width, start, count },
        Step::Product { target, source, weights, inputs, outputs, near } => {
            Step::Product { target, source: source + 8, weights, inputs, outputs, near }
        }
        Step::Join { target, first, second, counts } => Step::Join { target, first: first + 8, second, counts },
        Step::Move { target, source, start, count, add } => Step::Move { target, source: source + 8, start, count, add },
        Step::Clamp { .. } | Step::Clear { .. } => return None,
    })
}

#[test]
fn a_step_that_reads_its_neighbour_is_refused_unless_its_result_is_unused() {
    for sizes in &MODELS {
        let example = assemble(sizes);
        let mut at = 0;
        for step in &example.steps {
            let bytes = step.words(0).len() * 4;
            if let Some(moved) = moved(*step) {
                let mut program = example.program.clone();
                let level = program[at + 1];
                program[at..at + bytes].copy_from_slice(&moved.words(level).into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
                let refused = plan::recognise(&program, example.scratch, example.weight_bytes as u64).is_none();
                assert!(refused || matches!(step, Step::Join { counts, .. } if *counts == sizes.deep), "level {level} {step:?}");
            }
            at += bytes;
        }
    }
}

#[test]
fn short_programs_and_short_buffers_are_refused() {
    let example = assemble(&MODELS[0]);
    for length in 0..example.program.len() - 3 {
        assert!(plan::recognise(&example.program[..length], example.scratch, example.weight_bytes as u64).is_none());
    }
    assert!(plan::recognise(&example.program, example.scratch - 8, example.weight_bytes as u64).is_none());
    assert!(plan::recognise(&example.program, example.scratch, example.weight_bytes as u64 - 16).is_none());
}

#[test]
fn an_order_that_repeats_an_index_is_refused() {
    let mut random = Random(3);
    let example = assemble(&MODELS[0]);
    let network = plan::recognise(&example.program, example.scratch, example.weight_bytes as u64).unwrap();
    let constants: Vec<u16> = (0..CONSTANTS).map(|_| random.value(2.0)).collect();
    let table = table_of(INPUTS as u16, &constants, &feature_passes(&mut random));
    let features = Features::read(&table, HEADER, SMALL as usize).unwrap();
    let weights = weights_of(&example, &mut random);
    let made = |weights: &[u8]| plan::plan(&network, &features, weights, &weights[OUTPUT_IDS as usize..]).is_some();
    assert!(made(&weights));
    for at in [0, OUTPUT_IDS as usize] {
        let mut repeated = weights.clone();
        repeated.copy_within(at..at + 4, at + 4);
        assert!(!made(&repeated));
    }
}

#[test]
fn two_dispatches_match_every_step_followed_in_turn_on_d3d12() {
    let card = Card::new();
    for (seed, sizes) in MODELS.iter().enumerate() {
        for round in 0..3 {
            let mut random = Random(seed as u64 * 16 + round);
            let example = assemble(sizes);
            let weights = weights_of(&example, &mut random);
            let inputs: Vec<u16> = (0..INPUTS + 1).map(|_| random.value(1.5)).collect();
            let constants: Vec<u16> = (0..CONSTANTS).map(|_| to_half(0.25 + random.below(1000) as f32 / 400.0)).collect();
            let passes = feature_passes(&mut random);
            let table = table_of(INPUTS as u16, &constants, &passes);
            let network = plan::recognise(&example.program, example.scratch, weights.len() as u64).unwrap();
            let features = Features::read(&table, HEADER, SMALL as usize).unwrap();
            let plan = plan::plan(&network, &features, &weights, &weights[OUTPUT_IDS as usize..]).unwrap();
            let want = follow(&example.steps, example.scratch, &small_of(&inputs, &constants, &passes), &halves(&weights));
            let got = card.run(&plan.bytes, &weights, &bytes_of(&inputs), OUTPUTS);
            let distinct = want.iter().collect::<std::collections::HashSet<_>>().len();
            assert!(distinct > 1000, "only {distinct} distinct outputs");
            let wrong = differences(&got, &want);
            assert!(wrong.is_empty(), "model {seed} round {round}: {} of {OUTPUTS} differ, {:?}", wrong.len(), &wrong[..wrong.len().min(8)]);
        }
    }
}

fn read_back(buffer: &ID3D12Resource, bytes: usize) -> Vec<u8> {
    let mut from = std::ptr::null_mut();
    unsafe {
        buffer.Map(0, None, Some(&mut from)).unwrap();
        let held = std::slice::from_raw_parts(from.cast::<u8>(), bytes).to_vec();
        buffer.Unmap(0, None);
        held
    }
}

fn feature_program() -> Vec<u8> {
    [0x4e, 5, 0, 2, (HEADER as u32 / 8) << 7 | 2, 3, 0].into_iter().flat_map(u32::to_le_bytes).collect()
}

struct Character {
    example: Example,
    constants: Vec<u16>,
    passes: Vec<Vec<Lane>>,
    weights: Vec<u8>,
}

impl Character {
    fn new(seed: u64) -> Self {
        let mut random = Random(seed);
        let example = assemble(&MODELS[1]);
        let weights = weights_of(&example, &mut random);
        let constants = (0..CONSTANTS).map(|_| to_half(0.25 + random.below(1000) as f32 / 400.0)).collect();
        Self { example, constants, passes: feature_passes(&mut random), weights }
    }

    fn table(&self) -> Vec<u8> {
        bytes_of(&table_of(INPUTS as u16, &self.constants, &self.passes))
    }

    fn model(&self, key: Key) -> Model {
        Model {
            key,
            features: feature_program(),
            program: self.example.program.clone(),
            scratch_halves: self.example.scratch,
            inputs: INPUTS as u32,
            outputs: OUTPUTS,
        }
    }
}

fn keyed(identity: u64) -> Key {
    let slot = |index| Slot { index, asset: 0x100 + u64::from(index) };
    Key { identity, slots: [slot(1), slot(2)], weights: Range { address: 0x10_0000, bytes: 0 }, table: Range { address: 0x20_0000, bytes: 0 } }
}

#[test]
fn a_plan_is_made_of_whole_tables_alone() {
    let character = Character::new(77);
    let (table, weights) = (character.table(), &character.weights);
    let mut key = keyed(5);
    (key.table.bytes, key.weights.bytes) = (table.len() as u64, weights.len() as u64);
    let model = character.model(key);
    let network = plan::recognise(&model.program, model.scratch_halves, key.weights.bytes).unwrap();
    let read = |table: &[u8], weights: &[u8], at: u64, bytes: usize| {
        let from = if at == key.table.address { table } else { weights };
        from[..bytes].to_vec()
    };
    let made = super::planned(&model, &network, |at, n| read(&table, weights, at, n)).unwrap();
    assert_eq!(made.outputs, OUTPUTS);
    // Memory still loading reads as zeros.
    let none = vec![0u8; weights.len().max(table.len())];
    assert!(super::planned(&model, &network, |at, n| read(&none, weights, at, n)).is_err());
    assert!(super::planned(&model, &network, |at, n| read(&table, &none, at, n)).is_err());
}

#[test]
fn a_job_is_the_same_from_a_list_written_down() {
    let range = |address, bytes| Range { address, bytes };
    let job = Job { model: 3, input: range(0x7_0000_0140, 320), output: range(0x7_0001_0000, 30_924) };
    assert_eq!(super::job_of(&super::words(&job)), job);
}

#[test]
fn a_model_is_asked_for_again_a_few_times_and_forgotten_with_its_asset() {
    let mut all = vec![
        Known { key: keyed(1), stage: Stage::Ready(4) },
        Known { key: keyed(2), stage: Stage::Refused { asked: 0, tries: 1 } },
        Known { key: keyed(3), stage: Stage::Refused { asked: 0, tries: super::TRIES } },
        Known { key: keyed(4), stage: Stage::Making },
    ];
    use super::Found::*;
    assert_eq!([1, 4, 9].map(|n| super::find_in(&mut all, &keyed(n))), [Ready(4), Left, Unknown]);
    let asks = |all: &mut Vec<Known>, n| (1..1000).find(|_| super::find_in(all, &keyed(n)) == Unknown);
    assert_eq!(asks(&mut all, 2), Some(super::AGAIN_AFTER));
    assert_eq!(asks(&mut all, 3), None);
}

#[test]
fn ranges_overlap_only_where_they_share_a_byte() {
    let range = |address, bytes| Range { address, bytes };
    assert!(range(0x100, 0x10).overlaps(&range(0x10f, 1)));
    assert!(!range(0x100, 0x10).overlaps(&range(0x110, 0x10)));
    assert!(!range(0x110, 0x10).overlaps(&range(0x100, 0x10)));
}

/// Jobs recorded into a host list as a title list's stream has it, over title memory: what the shaders write comes
/// back to it, and nothing beside it changes.
#[test]
fn jobs_run_over_title_memory_on_the_card() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const SIZE: usize = 16 << 20;
    let host = crate::host::host().unwrap();
    let character = Character::new(77);
    let table = character.table();
    // SAFETY: fresh memory of this process, kept for its life.
    let base = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
    assert_ne!(base, 0);
    let put = |at: u64, bytes: &[u8]| {
        // SAFETY: inside the memory above.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (base + at) as *mut u8, bytes.len()) };
        Range { address: base + at, bytes: bytes.len() as u64 }
    };
    let mut key = keyed(77);
    key.table = put(0, &table);
    key.weights = put(0x40_0000, &character.weights);
    assert!(0x40_0000 + character.weights.len() < 0xc0_0000);
    let model = super::bound(&character.model(key)).unwrap();
    let mut random = Random(9);
    let bytes = OUTPUTS as usize * 2;
    for round in 0..3u64 {
        let jobs: Vec<(Job, Vec<u16>)> = (0..3u64)
            .map(|n| {
                let inputs: Vec<u16> = (0..INPUTS + 1).map(|_| random.value(1.5)).collect();
                let at = 0xc0_0000 + (round * 3 + n) * 0x2_0000;
                let input = put(at, &bytes_of(&inputs));
                let output = put(at + 0x1_0000, &vec![0x55u8; bytes + 256]);
                (super::checked(Job { model, input, output }).unwrap(), inputs)
            })
            .collect();
        let list = host.new_list().unwrap();
        let only: Vec<Job> = jobs.iter().map(|j| j.0).collect();
        super::dispatch(&list, &only);
        list.close();
        host.execute(&[&list]);
        let start = std::time::Instant::now();
        for (n, (job, inputs)) in jobs.iter().enumerate() {
            // SAFETY: as above.
            let now = || unsafe { std::slice::from_raw_parts(job.output.address as *const u8, bytes + 256) }.to_vec();
            while now()[..bytes].iter().all(|&b| b == 0x55) {
                assert!(start.elapsed().as_secs() < 30, "round {round} job {n}: nothing came back");
                crate::host::settle_for_suspend();
                std::thread::yield_now();
            }
            let got = now();
            let want = follow(&character.example.steps, character.example.scratch, &small_of(inputs, &character.constants, &character.passes), &halves(&character.weights));
            let wrong = differences(&halves(&got[..bytes]), &want);
            assert!(wrong.is_empty(), "round {round} job {n}: {} differ, {:?}", wrong.len(), &wrong[..wrong.len().min(4)]);
            assert!(got[bytes..].iter().all(|&b| b == 0x55), "round {round} job {n}: wrote past its output");
        }
    }
    let short = Job { model, input: Range { address: base, bytes: 16 }, output: Range { address: base + 0xff_0000, bytes: 1 << 15 } };
    assert_eq!(super::checked(short), None);
}

/// `cargo test ... what_the_two_dispatches_take -- --ignored --nocapture`
#[test]
#[ignore = "a measurement; needs a card with nothing else on it"]
fn what_the_two_dispatches_take() {
    let card = Card::new();
    for (seed, sizes) in MODELS.iter().enumerate() {
        let mut random = Random(seed as u64 * 16);
        let example = assemble(sizes);
        let weights = weights_of(&example, &mut random);
        let inputs: Vec<u16> = (0..INPUTS + 1).map(|_| random.value(1.5)).collect();
        let constants: Vec<u16> = (0..CONSTANTS).map(|_| to_half(0.25 + random.below(1000) as f32 / 400.0)).collect();
        let table = table_of(INPUTS as u16, &constants, &feature_passes(&mut random));
        let network = plan::recognise(&example.program, example.scratch, weights.len() as u64).unwrap();
        let features = Features::read(&table, HEADER, SMALL as usize).unwrap();
        let plan = plan::plan(&network, &features, &weights, &weights[OUTPUT_IDS as usize..]).unwrap();
        for upload in [true, false] {
            let took = card.time(&plan.bytes, &weights, &bytes_of(&inputs), OUTPUTS, upload);
            println!("model {seed}, tables in {}: the small half {:.3} ms, the wide one {:.3} ms", if upload { "the PC's memory" } else { "the card's" }, took[0], took[1]);
        }
    }
}

impl Card {
    /// Each dispatch 20 times on end: milliseconds a dispatch.
    fn time(&self, plan: &[u8], weights: &[u8], inputs: &[u8], outputs: u32, upload: bool) -> [f64; 2] {
        const TIMES: u32 = 20;
        let pipelines = Pipelines::new(&self.device).unwrap();
        let sent = [plan, weights, inputs].map(|bytes| self.upload(bytes));
        let sizes = [plan, weights, inputs].map(|b| b.len().next_multiple_of(256));
        let held = sizes.map(|n| self.buffer(D3D12_HEAP_TYPE_DEFAULT, n));
        let trunk = self.buffer(D3D12_HEAP_TYPE_DEFAULT, super::TRUNK_STRIDE as usize);
        let result = self.buffer(D3D12_HEAP_TYPE_DEFAULT, (outputs as usize * 2).next_multiple_of(4));
        let read = self.buffer(D3D12_HEAP_TYPE_READBACK, 256);
        unsafe {
            let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pipelines.trunk).unwrap();
            let mut heap: Option<ID3D12QueryHeap> = None;
            self.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 3, NodeMask: 0 }, &mut heap).unwrap();
            let heap = heap.unwrap();
            let change = |r: &ID3D12Resource, a, b| list.ResourceBarrier(&[crate::host::transition(r, a, b)]);
            for n in 0..3 {
                change(&held[n], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
                list.CopyBufferRegion(&held[n], 0, &sent[n], 0, sizes[n] as u64);
                change(&held[n], D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ);
            }
            let from = if upload { &sent } else { &held };
            let uav = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
            list.SetComputeRootSignature(&pipelines.root);
            list.SetComputeRootConstantBufferView(0, from[0].GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(1, from[0].GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(2, from[1].GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(3, from[2].GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(4, trunk.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(5, result.GetGPUVirtualAddress());
            list.ResourceBarrier(&[uav.clone()]);
            list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            for (n, (pipeline, groups)) in [(&pipelines.trunk, 1), (&pipelines.wide, outputs.div_ceil(WIDE_GROUP))].into_iter().enumerate() {
                list.SetPipelineState(pipeline);
                for _ in 0..TIMES {
                    list.Dispatch(groups, 1, 1);
                    list.ResourceBarrier(&[uav.clone()]);
                }
                list.EndQuery(&heap, D3D12_QUERY_TYPE_TIMESTAMP, n as u32 + 1);
            }
            list.ResolveQueryData(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 3, &read, 0);
            list.Close().unwrap();
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            let ticks: Vec<u64> = read_back(&read, 24).chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
            let ms = |a: u64, b: u64| (b - a) as f64 * 1e3 / queue.GetTimestampFrequency().unwrap() as f64 / f64::from(TIMES);
            [ms(ticks[0], ticks[1]), ms(ticks[1], ticks[2])]
        }
    }
}
