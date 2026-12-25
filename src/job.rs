//! A bake or preview that was started with `app_start`.
//!
//! The render thread is the only owner of `Glim`. Everything another thread can access while it's
//! running is in `JobShared`, and the embedding application polls for the state, there are no callbacks.

use std::{
    any::Any,
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
};

use crate::{
    Glim,
    bindings::{CoordinateSystem, Log},
    initialize_render,
    lights::Light,
    sh::SHProbeL2,
};

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JobState {
    Running = 0,
    Done = 1,
    Cancelled = 2,
    /// the reason is logged as an error
    Failed = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct JobStatus {
    pub state: JobState,
    pub progress: f32,
}

pub struct JobShared {
    coordinate_system: CoordinateSystem,
    cancel: AtomicBool,
    state: Mutex<JobState>,
    /// lights to replace the current ones with, taken by the preview at the start of a frame
    lights: Mutex<Option<Vec<Light>>>,
    probes: Mutex<Vec<SHProbeL2>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

impl JobShared {
    pub fn new(coordinate_system: CoordinateSystem) -> Self {
        Self {
            coordinate_system,
            cancel: AtomicBool::new(false),
            state: Mutex::new(JobState::Running),
            lights: Mutex::new(None),
            probes: Mutex::new(Vec::new()),
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn take_lights(&self) -> Option<Vec<Light>> {
        lock(&self.lights).take()
    }

    pub fn set_probes(&self, probes: Vec<SHProbeL2>) {
        *lock(&self.probes) = probes;
    }
}

pub struct BakeJob {
    shared: Arc<JobShared>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for BakeJob {
    fn drop(&mut self) {
        self.shared.cancel.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub fn panic_message(err: Box<dyn Any + Send>) -> String {
    if let Some(s) = err.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = err.downcast_ref::<String>() {
        s.clone()
    } else {
        "Unknown panic payload type".to_owned()
    }
}

fn run(mut app: Box<Glim>) {
    let shared = app.job.clone();

    let mut failed = app.setup_failed;
    if !failed {
        // app outlives the unwind, dropping it could panic again and abort the process
        if let Err(err) = catch_unwind(AssertUnwindSafe(|| initialize_render(&mut app))) {
            Log::error(&panic_message(err));
            failed = true;
        }
    }

    if let Err(err) = catch_unwind(AssertUnwindSafe(move || drop(app))) {
        Log::error(&panic_message(err));
        failed = true;
    }

    // last, everything is freed and all files are written once the job isn't running
    *lock(&shared.state) = if failed {
        JobState::Failed
    } else if shared.is_cancelled() {
        JobState::Cancelled
    } else {
        JobState::Done
    };
}

/// Starts the bake or preview and takes ownership of `app`, it can't be used after this.
/// Without `new_thread` this returns once it's finished.
/// The job has to be freed with `bake_free`.
#[unsafe(no_mangle)]
pub extern "C" fn app_start(app: *mut Glim, new_thread: bool) -> *mut BakeJob {
    if app.is_null() {
        return std::ptr::null_mut();
    }

    let mut app = unsafe { Box::from_raw(app) };
    let shared = app.job.clone();

    let bound_to_thread = app
        .preview_host
        .as_ref()
        .is_some_and(|host| host.bound_to_thread());
    if new_thread && bound_to_thread {
        Log::error("the preview window can only run on the thread that created it");
        app.setup_failed = true;
    }

    let mut thread = None;
    if new_thread && !bound_to_thread {
        let spawned = std::thread::Builder::new()
            .name("Glim".to_owned())
            .spawn(move || run(app));

        match spawned {
            Ok(handle) => thread = Some(handle),
            Err(err) => {
                Log::error(&format!("failed to create the render thread: {err}"));
                *lock(&shared.state) = JobState::Failed;
            }
        }
    } else {
        run(app);
    }

    Box::into_raw(Box::new(BakeJob { shared, thread }))
}

#[unsafe(no_mangle)]
pub extern "C" fn bake_poll(job: *const BakeJob) -> JobStatus {
    let state = match unsafe { job.as_ref() } {
        Some(job) => *lock(&job.shared.state),
        None => JobState::Failed,
    };

    JobStatus {
        state,
        progress: Log::current_progress(),
    }
}

/// Doesn't wait, the job is still running until `bake_poll` returns another state
#[unsafe(no_mangle)]
pub extern "C" fn bake_cancel(job: *const BakeJob) {
    if let Some(job) = unsafe { job.as_ref() } {
        job.shared.cancel.store(true, Ordering::Relaxed);
    }
}

/// Replaces the lights in the preview, the count has to be the same as when it was started
#[unsafe(no_mangle)]
pub extern "C" fn bake_set_lights(job: *const BakeJob, lights: *const Light, count: u32) {
    let Some(job) = (unsafe { job.as_ref() }) else {
        return;
    };
    if lights.is_null() || count == 0 {
        return;
    }

    let mut lights = unsafe { slice::from_raw_parts(lights, count as usize) }.to_vec();
    for light in &mut lights {
        light.transform(job.shared.coordinate_system);
    }
    *lock(&job.shared.lights) = Some(lights);
}

/// Copies the baked probes in the order they were added and returns their count.
/// Nothing is copied if there are more than `capacity`.
#[unsafe(no_mangle)]
pub extern "C" fn bake_copy_probes(job: *const BakeJob, out: *mut SHProbeL2, capacity: u32) -> u32 {
    let Some(job) = (unsafe { job.as_ref() }) else {
        return 0;
    };

    let probes = lock(&job.shared.probes);
    if !out.is_null() && probes.len() <= capacity as usize {
        unsafe { std::ptr::copy_nonoverlapping(probes.as_ptr(), out, probes.len()) };
    }
    probes.len() as u32
}

/// Cancels the job if it's still running and waits for it
#[unsafe(no_mangle)]
pub extern "C" fn bake_free(job: *mut BakeJob) {
    if !job.is_null() {
        drop(unsafe { Box::from_raw(job) });
    }
}
