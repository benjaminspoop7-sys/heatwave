//! The title's character network in two dispatches a job instead of some 184.
//!
//! The title evaluates a small neural network on the card for its characters: a program of 184 steps, each a
//! dispatch with a barrier after it. The network is known: `plan` reads the title's program step by step and
//! refuses any that is not the one the two shaders here (`char_graph/fused.hlsl`) compute, bit for bit. What is
//! refused, or cannot be looked at, runs as the title has it.
//!
//! From larp-more-better 0.9.0 (GPL-3.0-or-later), which measured 0.53 to 0.14 ms of recording with it. Ours
//! reads the model's tables from title memory on the processor, where theirs reads them back from the card, and a
//! list written down (`crate::list::thin`) carries numbers alone: a model bound stays for the run.

mod plan;

use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATES,
    D3D12_SHADER_BYTECODE, ID3D12Device, ID3D12PipelineState, ID3D12Resource, ID3D12RootSignature,
};

use crate::askwhy::{Ask, Who};
use crate::barriers::{Wait, wait};
use crate::host::{HostList, host, transition};
use crate::hostmem::Pool;
use crate::object::This;
use crate::shadow::Shadow;

const TRUNK_CODE: &[u8] = include_bytes!("char_graph/trunk.dxil");
const WIDE_CODE: &[u8] = include_bytes!("char_graph/wide.dxil");
const WIDE_GROUP: u32 = 64;
/// The jobs of one phase, and the models bound in a run, at the most.
pub const JOBS: usize = 32;
const MODELS: usize = 32;
const TRUNK_STRIDE: u64 = 4096;
/// A model whose tables were not right (still loading) is looked at again after so many asks, so many times.
const AGAIN_AFTER: u32 = 120;
const TRIES: u32 = 5;
const PLAN_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

/// Bytes of title memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Range {
    pub address: u64,
    pub bytes: u64,
}

impl Range {
    pub fn overlaps(&self, other: &Self) -> bool {
        let end = |range: &Self| range.address.saturating_add(range.bytes);
        self.address.max(other.address) < end(self).min(end(other))
    }
}

/// A place in the title's table of weight buffers and the asset it held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Slot {
    pub index: u32,
    pub asset: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Key {
    pub identity: u64,
    pub slots: [Slot; 2],
    pub weights: Range,
    pub table: Range,
}

pub struct Model {
    pub key: Key,
    pub features: Vec<u8>,
    pub program: Vec<u8>,
    pub scratch_halves: usize,
    pub inputs: u32,
    pub outputs: u32,
}

/// A job for a model bound: its number, and where it reads and writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub model: usize,
    pub input: Range,
    pub output: Range,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found {
    Ready(usize),
    /// Not seen yet: [`bind`] it.
    Unknown,
    /// Being made, or not for us.
    Left,
}

/// A model whose plan is made and whose buffers exist.
struct Bound {
    plan: ID3D12Resource,
    upload: ID3D12Resource,
    address: u64,
    bytes: u64,
    /// A list that fills `plan` was submitted.
    sent: Arc<AtomicBool>,
    weights: Range,
    inputs: u32,
    outputs: u32,
}
// SAFETY: D3D12 resources are free-threaded; the rest is plain.
unsafe impl Send for Bound {}
// SAFETY: as above.
unsafe impl Sync for Bound {}

/// The models bound in the run, by number: never let go of, as lists name them by it.
static BOUND: [OnceLock<Bound>; MODELS] = [const { OnceLock::new() }; MODELS];
static TAKEN: AtomicU64 = AtomicU64::new(0);

enum Stage {
    Making,
    Ready(usize),
    Refused { asked: u32, tries: u32 },
}

struct Known {
    key: Key,
    stage: Stage,
}

static KNOWN: Mutex<Vec<Known>> = Mutex::new(Vec::new());

/// Jobs made here, and jobs a list had to leave out as their memory was gone.
static MADE: AtomicU64 = AtomicU64::new(0);
static LOST: AtomicU64 = AtomicU64::new(0);

fn known() -> std::sync::MutexGuard<'static, Vec<Known>> {
    KNOWN.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn find(key: &Key) -> Found {
    find_in(&mut known(), key)
}

fn find_in(all: &mut Vec<Known>, key: &Key) -> Found {
    let Some(at) = all.iter().position(|k| k.key == *key) else { return Found::Unknown };
    match &mut all[at].stage {
        Stage::Ready(n) => Found::Ready(*n),
        Stage::Making => Found::Left,
        Stage::Refused { asked, tries } => {
            *asked += 1;
            if *asked >= AGAIN_AFTER && *tries < TRIES { Found::Unknown } else { Found::Left }
        }
    }
}

/// Forgets every model whose weight slots no longer hold the assets it was read from. `asset`: what a slot holds.
pub fn keep_live(asset: impl Fn(u32) -> u64) {
    known().retain(|k| k.key.slots.iter().all(|slot| asset(slot.index) == slot.asset));
}

/// Reads a new model's tables and makes its plan on a thread of its own.
pub fn bind(model: Model) {
    {
        let mut all = known();
        let tries = match all.iter().position(|k| k.key == model.key).map(|at| all.swap_remove(at).stage) {
            Some(Stage::Refused { tries, .. }) => tries,
            Some(_) => return,
            None => 0,
        };
        let key = model.key;
        all.push(Known { key, stage: Stage::Making });
        drop(all);
        let made = std::thread::Builder::new().name("larp-char-graph".into()).spawn(move || {
            let bound = bound(&model);
            match &bound {
                Ok(n) => tracing::info!(number = n, "character network: made in two dispatches (LARP_CHARGRAPH_FUSE=0: the title's 184)"),
                Err(why) => tracing::info!(why, tries, "character network: a model is left to the title"),
            }
            if let Some(k) = known().iter_mut().find(|k| k.key == key) {
                k.stage = match bound {
                    Ok(n) => Stage::Ready(n),
                    Err(_) => Stage::Refused { asked: 0, tries: tries + 1 },
                };
            }
        });
        if made.is_err()
            && let Some(k) = known().iter_mut().find(|k| k.key == key)
        {
            k.stage = Stage::Refused { asked: 0, tries: TRIES };
        }
    }
}

fn bound(model: &Model) -> Result<usize, &'static str> {
    let host = host().ok_or("no device")?;
    pipelines().ok_or("no pipelines")?;
    trunk_buffer().ok_or("no buffer")?;
    let network = plan::recognise(&model.program, model.scratch_halves, model.key.weights.bytes).ok_or("another program")?;
    let plan = planned(model, &network, |from, bytes| title_bytes(from, bytes))?;
    let bytes = plan.bytes.len() as u64;
    let (upload, mapped) = host.upload_buffer(Pool::Bind, bytes).ok_or("no upload memory")?;
    if mapped.is_null() {
        return Err("no upload memory");
    }
    // SAFETY: the mapping has the plan's bytes.
    unsafe { std::ptr::copy_nonoverlapping(plan.bytes.as_ptr(), mapped, plan.bytes.len()) };
    let held = host.uav_buffer(Pool::Bind, bytes).ok_or("no card memory")?;
    // SAFETY: a plain query.
    let address = unsafe { held.GetGPUVirtualAddress() };
    let n = TAKEN.fetch_add(1, Relaxed) as usize;
    let place = BOUND.get(n).ok_or("too many models in one run")?;
    let _ = place.set(Bound {
        plan: held,
        upload,
        address,
        bytes,
        sent: Arc::new(AtomicBool::new(false)),
        weights: model.key.weights,
        inputs: model.inputs,
        outputs: model.outputs,
    });
    Ok(n)
}

/// The bytes at a title address; zeros where there is no memory (which no plan takes).
fn title_bytes(from: u64, bytes: usize) -> Vec<u8> {
    let mut held = vec![0u8; bytes];
    crate::host::copy_mapped(held.as_mut_ptr(), from as *const u8, bytes, false);
    held
}

fn planned(model: &Model, network: &plan::Network, read: impl Fn(u64, usize) -> Vec<u8>) -> Result<plan::Plan, &'static str> {
    let end = |at: u32, count: u32| at as usize + count as usize * 4;
    let picks = end(network.input_ids, network.gathered).max(end(network.output_ids, network.outputs));
    let table = model.key.table.bytes as usize;
    if table > 1 << 16 || !table.is_multiple_of(4) || picks > 1 << 20 || picks as u64 > model.key.weights.bytes {
        return Err("tables of another size");
    }
    let halves = read(model.key.table.address, table);
    let halves: Vec<u16> = halves.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let rest = read(model.key.weights.address, picks);
    let make = || {
        let header = plan::feature_table(&model.features)?;
        let features = plan::Features::read(&halves, header, network.small as usize)?;
        let picks = |at: u32| rest.get(at as usize..);
        let plan = plan::plan(network, &features, picks(network.input_ids)?, picks(network.output_ids)?)?;
        let agreed = features.inputs == model.inputs && plan.outputs == model.outputs;
        (agreed && u64::from(plan.trunk_halves) * 2 <= TRUNK_STRIDE).then_some(plan)
    };
    make().ok_or("tables that are not whole, or another network")
}

struct Pipelines {
    root: ID3D12RootSignature,
    trunk: ID3D12PipelineState,
    wide: ID3D12PipelineState,
}
// SAFETY: free-threaded objects.
unsafe impl Send for Pipelines {}
// SAFETY: as above.
unsafe impl Sync for Pipelines {}

impl Pipelines {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: the shaders built in, which carry their root signature.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, TRUNK_CODE)? };
        let pipeline = |code: &'static [u8]| {
            let mut description = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: ManuallyDrop::new(Some(root.clone())),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            };
            // SAFETY: a whole description; its reference to the root signature is let go right after.
            unsafe {
                let made = device.CreateComputePipelineState(&description);
                ManuallyDrop::drop(&mut description.pRootSignature);
                made
            }
        };
        let (trunk, wide) = (pipeline(TRUNK_CODE)?, pipeline(WIDE_CODE)?);
        Ok(Self { root, trunk, wide })
    }
}

fn pipelines() -> Option<&'static Pipelines> {
    static PIPELINES: OnceLock<Option<Pipelines>> = OnceLock::new();
    let made = PIPELINES.get_or_init(|| {
        Pipelines::new(&host()?.device).inspect_err(|error| tracing::warn!(%error, "character network: no pipelines")).ok()
    });
    made.as_ref()
}

/// The small half of each job's result, which its second dispatch reads.
struct Trunk {
    _buffer: ID3D12Resource,
    address: u64,
}
// SAFETY: a free-threaded object and its address.
unsafe impl Send for Trunk {}
// SAFETY: as above.
unsafe impl Sync for Trunk {}

fn trunk_buffer() -> Option<&'static Trunk> {
    static TRUNK: OnceLock<Option<Trunk>> = OnceLock::new();
    let made = TRUNK.get_or_init(|| {
        let buffer = host()?.uav_buffer(Pool::Bind, TRUNK_STRIDE * JOBS as u64)?;
        // SAFETY: a plain query.
        let address = unsafe { buffer.GetGPUVirtualAddress() };
        Some(Trunk { _buffer: buffer, address })
    });
    made.as_ref()
}

fn copy_of(range: Range) -> Option<Arc<Shadow>> {
    crate::shadow::find(range.address, range.bytes).filter(|held| held.left(range.address) >= range.bytes)
}

/// The job with its ranges cut to what the model reads and writes; none if they are too short, not aligned, or
/// in no buffer of the title's.
pub fn checked(mut job: Job) -> Option<Job> {
    let model = BOUND.get(job.model)?.get()?;
    let (input, output) = (u64::from(model.inputs) * 2, u64::from(model.outputs) * 2);
    let aligned = [job.input.address, job.output.address, model.weights.address].iter().all(|at| at.is_multiple_of(4));
    if job.input.bytes < input || job.output.bytes < output || !aligned {
        return None;
    }
    job.input.bytes = input.next_multiple_of(4).min(job.input.bytes);
    job.output.bytes = output;
    [model.weights, job.input, job.output].into_iter().all(|range| copy_of(range).is_some()).then_some(job)
}

/// The numbers a list written down keeps of a job, and back.
pub(crate) const WORDS: usize = 5;

pub(crate) fn words(job: &Job) -> [u64; WORDS] {
    [job.model as u64, job.input.address, job.input.bytes, job.output.address, job.output.bytes]
}

pub(crate) fn job_of(w: &[u64]) -> Job {
    Job {
        model: w[0] as usize,
        input: Range { address: w[1], bytes: w[2] },
        output: Range { address: w[3], bytes: w[4] },
    }
}

/// Records `jobs`, each [`checked`], into the title's list `command`, in its place among the list's calls. False:
/// nothing was recorded.
///
/// # Safety
/// `command` is null or an open title list this thread records into.
pub unsafe fn record(command: usize, jobs: &[Job]) -> bool {
    // SAFETY: by contract.
    !jobs.is_empty() && jobs.len() <= JOBS && unsafe { crate::list::character_jobs(command as This, jobs) }
}

/// The two dispatches of each job, on the list of ours.
pub(crate) fn dispatch(list: &HostList, jobs: &[Job]) {
    let (Some(pipelines), Some(trunk)) = (pipelines(), trunk_buffer()) else { return };
    let mut work: Vec<(&'static Bound, [u64; 5])> = Vec::with_capacity(jobs.len());
    let commands = &list.list;
    let mut opened: Vec<&'static Bound> = Vec::new();
    for job in jobs {
        let Some(model) = BOUND.get(job.model).and_then(OnceLock::get) else { continue };
        let (Some(weights), Some(input), Some(output)) = (copy_of(model.weights), copy_of(job.input), copy_of(job.output)) else {
            if LOST.fetch_add(1, Relaxed) == 0 {
                tracing::warn!("character network: a job's buffers were gone when its list was made; its outputs stay as they were");
            }
            continue;
        };
        if !opened.iter().any(|m| std::ptr::eq(*m, model)) {
            open_plan(list, model);
            opened.push(model);
        }
        let read = |held: &Arc<Shadow>, range: Range| {
            held.refresh(list, range.address, range.bytes, Ask::sized(Who::RootSrvSized, range.bytes));
            held.gpu(range.address)
        };
        let weights = read(&weights, model.weights);
        let from = read(&input, job.input);
        let to = read(&output, job.output);
        output.gpu_writes(list, job.output.address, job.output.bytes);
        work.push((model, [model.address, weights, from, trunk.address + TRUNK_STRIDE * work.len() as u64, to]));
    }
    if work.is_empty() {
        return;
    }
    let bind = |[plan, weights, input, trunk, result]: [u64; 5]| {
        // SAFETY: an open list with the root signature set; the buffers are held by the list or for the run.
        unsafe {
            commands.SetComputeRootConstantBufferView(0, plan);
            commands.SetComputeRootShaderResourceView(1, plan);
            commands.SetComputeRootShaderResourceView(2, weights);
            commands.SetComputeRootShaderResourceView(3, input);
            commands.SetComputeRootUnorderedAccessView(4, trunk);
            commands.SetComputeRootUnorderedAccessView(5, result);
        }
    };
    list.keep_pipeline(&pipelines.trunk, &pipelines.root);
    list.keep_pipeline(&pipelines.wide, &pipelines.root);
    // What wrote the inputs, and the frame before's use of the small halves.
    wait(list, Wait::NetworkBefore);
    // SAFETY: an open list.
    unsafe {
        commands.SetComputeRootSignature(&pipelines.root);
        commands.SetPipelineState(&pipelines.trunk);
        for &(_, views) in &work {
            bind(views);
            commands.Dispatch(1, 1, 1);
        }
    }
    wait(list, Wait::NetworkBetween);
    // SAFETY: as above.
    unsafe {
        commands.SetPipelineState(&pipelines.wide);
        for &(model, views) in &work {
            bind(views);
            commands.Dispatch(model.outputs.div_ceil(WIDE_GROUP), 1, 1);
        }
    }
    wait(list, Wait::NetworkAfter);
    for model in opened {
        change(list, model, PLAN_READ, D3D12_RESOURCE_STATE_COMMON);
    }
    let all = MADE.fetch_add(work.len() as u64, Relaxed) + work.len() as u64;
    if all.is_power_of_two() && all >= 1024 {
        tracing::info!(jobs = all, lost = LOST.load(Relaxed), "character network: jobs made in two dispatches so far");
    }
}

fn change(list: &HostList, model: &Bound, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) {
    list.noted_barrier();
    // SAFETY: an open list; the plan lives for the run.
    unsafe { list.list.ResourceBarrier(&[transition(&model.plan, before, after)]) };
}

/// Makes a model's plan readable, filling it first until a list that does so was submitted. (Lists made after that
/// are submitted after it.)
fn open_plan(list: &HostList, model: &'static Bound) {
    if model.sent.load(Acquire) {
        change(list, model, D3D12_RESOURCE_STATE_COMMON, PLAN_READ);
        return;
    }
    change(list, model, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
    // SAFETY: an open list; both buffers live for the run and have so many bytes.
    unsafe { list.list.CopyBufferRegion(&model.plan, 0, &model.upload, 0, model.bytes) };
    change(list, model, D3D12_RESOURCE_STATE_COPY_DEST, PLAN_READ);
    let sent = model.sent.clone();
    list.defer_host(move || sent.store(true, Release));
}

#[cfg(test)]
mod tests;
