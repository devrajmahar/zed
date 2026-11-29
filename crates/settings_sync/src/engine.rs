use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, SystemTime};

use anyhow::{Context as _, Result, anyhow};
use cloud_api_client::{
    ListSyncedSettingsHistoryResponse, SYNCED_SETTINGS_KIND_SETTINGS, SyncedSettingsGroupTarget,
    SyncedSettingsHost, UpdateSyncedSettingsBody,
};
use feature_flags::{FeatureFlagAppExt as _, SettingsSyncFeatureFlag};
use fs::{FileLock, FileLockKind, Fs, RenameOptions};
use futures::channel::{mpsc, oneshot};
use futures::future::LocalBoxFuture;
use futures::{FutureExt as _, StreamExt as _, select_biased};
use gpui::{
    App, AppContext as _, AsyncApp, Context, EventEmitter, FutureExt as _, SharedString,
    Subscription, Task, WeakEntity,
};
use rand::Rng as _;
use serde::{Deserialize, Serialize};
use settings::SettingsStore;

use crate::document::{
    DocumentSpec, FirstSyncChoice, FirstSyncPreview, Plan, PlanError, PlanInput, SyncBase,
    check_local, plan, restored_text, reverted_text,
};
use crate::merge::{Conflict, changed_by};
use crate::server::{Identity, ServerError, SettingsSyncServer};

pub(crate) const SYNC_DEBOUNCE: Duration = Duration::from_secs(1);
pub(crate) const RECONCILE_INTERVAL: Duration = Duration::from_secs(10 * 60);
pub(crate) const RETRY_INITIAL_DELAY: Duration = Duration::from_secs(10);
pub(crate) const MAX_PUSH_ATTEMPTS: u32 = 3;
pub(crate) const SYNC_LOCK_TIMEOUT: Duration = Duration::from_secs(5);
pub(crate) const LOCK_FILE: &str = "lock";
const RETRY_MAX_DELAY: Duration = Duration::from_secs(10 * 60);
const PUSH_RETRY_BACKOFF: Duration = Duration::from_millis(500);
const PUSH_RETRY_MAX_JITTER_MILLIS: u64 = 250;
const BACKUP_SLOTS: usize = 3;
const BACKUPS_DIR: &str = "backups";
const LOCK_TAKEN: &str = "another Zed is syncing this settings file";
/// The cloud's limit, checked here so that a document above it is not uploaded on every retry.
const MAX_DOCUMENT_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub enum SyncStatus {
    Off,
    SignedOut,
    /// The switch is on, and the account cannot sync: the feature is off for it.
    Unavailable,
    WaitingForDecision,
    Syncing,
    Synced,
    Stopped(StopReason),
    Failed(SharedString),
}

#[derive(Clone, Debug, PartialEq)]
pub enum StopReason {
    UpdateRequired,
    MigrationRequired,
    /// Zed cannot load the settings file, and says so by itself.
    UnreadableSettings(SharedString),
    InvalidSettings(SharedString),
    TooLarge,
    Contended,
    /// The cloud refused a request for good, or holds settings that this Zed does not take.
    Rejected(SharedString),
}

#[derive(Clone, Debug, PartialEq)]
pub enum PendingDecision {
    Consent {
        /// The cloud copy that this device synced with was erased, or the device was removed
        /// or moved, outside this Zed.
        cloud_copy_removed: bool,
    },
    JoinGroup,
    FirstSync(Arc<FirstSyncPreview>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct SyncConflict {
    pub conflict: Conflict,
    pub changed_by: Option<String>,
    /// The cloud version at which the cycle that found the conflict ended: the same two
    /// values can lose to each other again later, and that is another conflict.
    pub version: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LastSync {
    pub group_id: String,
    pub version: u64,
    pub at: SystemTime,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EraseScope {
    /// The group with this id, which must be the one of this device.
    Group(String),
    Account,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SettingsSyncEvent {
    HostsChanged,
}

pub struct SettingsSyncEngine {
    server: Arc<dyn SettingsSyncServer>,
    fs: Arc<dyn Fs>,
    state_dir: PathBuf,
    status: SyncStatus,
    pending_decision: Option<PendingDecision>,
    /// What is selected for the first sync that is asked, with the group that it is asked for.
    first_sync_choice: Option<(String, FirstSyncChoice)>,
    approved_first_sync: Option<(Arc<FirstSyncPreview>, FirstSyncChoice)>,
    conflicts: Vec<SyncConflict>,
    last_sync: Option<LastSync>,
    last_seen_text: Option<String>,
    seen_account_id: Option<u32>,
    /// Whether the consent is given and the operation that records it has not run yet.
    is_consent_accepted: bool,
    triggers: mpsc::UnboundedSender<Trigger>,
    _sync_loop: Task<()>,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<SettingsSyncEvent> for SettingsSyncEngine {}

impl SettingsSyncEngine {
    pub fn new(
        server: Arc<dyn SettingsSyncServer>,
        fs: Arc<dyn Fs>,
        state_dir: PathBuf,
        cx: &mut Context<Self>,
    ) -> Self {
        let (triggers, trigger_receiver) = mpsc::unbounded();
        triggers.unbounded_send(Trigger::Refresh).ok();
        let weak_engine = cx.weak_entity();
        Self {
            server,
            fs,
            state_dir,
            status: SyncStatus::Off,
            pending_decision: None,
            first_sync_choice: None,
            approved_first_sync: None,
            conflicts: Vec::new(),
            last_sync: None,
            last_seen_text: None,
            seen_account_id: None,
            is_consent_accepted: false,
            triggers,
            _sync_loop: cx.spawn(async move |engine, cx| {
                Self::run(engine, trigger_receiver, cx).await;
            }),
            _subscriptions: Vec::from([
                cx.observe_global::<SettingsStore>(|engine, _| engine.trigger(Trigger::Local)),
                cx.observe_flag::<SettingsSyncFeatureFlag, _>(move |_, cx| {
                    weak_engine.update(cx, |engine, _| engine.refresh()).ok();
                }),
            ]),
        }
    }

    pub fn status(&self) -> &SyncStatus {
        if self.has_seen_account() || !is_of_an_account(&self.status) {
            &self.status
        } else {
            &SyncStatus::Syncing
        }
    }

    /// A question is asked of one account, and is no question for another that signs in.
    pub fn pending_decision(&self) -> Option<&PendingDecision> {
        self.pending_decision
            .as_ref()
            .filter(|_| self.has_seen_account())
    }

    pub fn conflicts(&self) -> &[SyncConflict] {
        if self.has_seen_account() {
            &self.conflicts
        } else {
            &[]
        }
    }

    pub fn last_sync(&self) -> Option<&LastSync> {
        self.last_sync.as_ref().filter(|_| self.has_seen_account())
    }

    /// Whether a question is answered and the answer is not carried out yet.
    pub fn is_decision_answered(&self) -> bool {
        self.is_consent_accepted || self.approved_first_sync.is_some()
    }

    pub fn system_id(&self) -> Option<String> {
        Some(self.server.identity()?.system_id)
    }

    pub fn account_id(&self) -> Option<u32> {
        Some(self.server.identity()?.account_id)
    }

    pub fn backups_dir(&self) -> PathBuf {
        self.state_dir.join(BACKUPS_DIR)
    }

    pub fn refresh(&mut self) {
        self.trigger(Trigger::Refresh);
    }

    /// The status, the question, the conflicts and the last sync belong to the account that
    /// the last cycle ran for: until a cycle has started for the account that is signed in
    /// now, there is nothing to show of them, and that cycle starts with none of them.
    fn has_seen_account(&self) -> bool {
        self.account_id() == self.seen_account_id
    }

    pub fn dismiss_conflicts(&mut self, cx: &mut Context<Self>) {
        self.conflicts.clear();
        cx.notify();
    }

    pub fn accept_consent(&mut self, cx: &mut Context<Self>) -> Task<Result<()>> {
        let (server, fs, state_dir) =
            (self.server.clone(), self.fs.clone(), self.state_dir.clone());
        let is_asked = matches!(
            self.pending_decision(),
            Some(PendingDecision::Consent { .. })
        );
        if is_asked {
            // The question is answered: whatever closes it from now on is not a "no".
            self.pending_decision = None;
            self.is_consent_accepted = true;
            cx.notify();
            self.set_status(SyncStatus::Syncing, cx);
        }
        let (engine, mut async_cx) = (cx.weak_entity(), cx.to_async());
        self.run_between_cycles(cx, move |identity| async move {
            let recorded = async {
                anyhow::ensure!(is_asked, "settings sync does not wait for a consent");
                let (identity, _lock) =
                    lock_action(identity, server.as_ref(), &fs, &state_dir, &async_cx).await?;
                // The consent is for the group that this device is in now: when the group is
                // erased before the first sync, the device must find itself in another one.
                let group_id = server
                    .list_hosts(&identity)
                    .await?
                    .into_iter()
                    .find(|host| host.system_id == identity.system_id)
                    .map(|host| host.group_id);
                let mut state = load_state(fs.as_ref(), &state_dir).await;
                if state.account_id != Some(identity.account_id) {
                    state = SyncState {
                        account_id: Some(identity.account_id),
                        ..state.reset()
                    };
                }
                if !state.consented {
                    state.group_id = group_id;
                }
                state.consented = true;
                state.cloud_copy_removed = false;
                store_state(fs.as_ref(), &state_dir, &state).await
            }
            .await;
            engine
                .update(&mut async_cx, |engine, cx| {
                    engine.is_consent_accepted = false;
                    cx.notify();
                })
                .ok();
            recorded
        })
    }

    /// Puts this device into a group. A device that is in a group already moves, and the
    /// next cycle combines its settings with the new group's like a first sync.
    pub fn join_group(
        &mut self,
        group: SyncedSettingsGroupTarget,
        label: String,
        cx: &mut Context<Self>,
    ) -> Task<Result<()>> {
        let (server, fs, state_dir) =
            (self.server.clone(), self.fs.clone(), self.state_dir.clone());
        let (engine, mut async_cx) = (cx.weak_entity(), cx.to_async());
        let joined = self.run_between_cycles(cx, move |identity| async move {
            let (identity, _lock) =
                lock_action(identity, server.as_ref(), &fs, &state_dir, &async_cx).await?;
            let host = server.join_group(&identity, label, group).await?;
            // A cycle that finds this device in a group that is not recorded here takes the
            // cloud copy for replaced, and asks before it uploads again.
            let mut state = load_state(fs.as_ref(), &state_dir).await;
            if state.account_id == Some(identity.account_id)
                && state.group_id.as_ref() != Some(&host.group_id)
            {
                state.group_id = Some(host.group_id);
                state.base = None;
                state.attempt = None;
                store_state(fs.as_ref(), &state_dir, &state).await?;
                engine
                    .update(&mut async_cx, |engine, cx| {
                        engine.last_sync = None;
                        cx.notify();
                    })
                    .ok();
            }
            Ok(())
        });
        Self::announce_hosts(joined, cx)
    }

    pub fn first_sync_choice(&self) -> FirstSyncChoice {
        self.first_sync_choice
            .as_ref()
            .map_or(FirstSyncChoice::Merge, |(_, choice)| *choice)
    }

    /// Selects without carrying out. A choice that was carried out without success before is
    /// not tried again: it is not what is selected anymore.
    pub fn select_first_sync_choice(&mut self, choice: FirstSyncChoice, cx: &mut Context<Self>) {
        let Some(PendingDecision::FirstSync(preview)) = self.pending_decision() else {
            return;
        };
        let selection = Some((preview.group_id.clone(), choice));
        if self.first_sync_choice == selection {
            return;
        }
        self.first_sync_choice = selection;
        self.approved_first_sync = None;
        cx.notify();
    }

    pub fn choose_first_sync(
        &mut self,
        preview: Arc<FirstSyncPreview>,
        choice: FirstSyncChoice,
        cx: &mut Context<Self>,
    ) {
        self.first_sync_choice = Some((preview.group_id.clone(), choice));
        self.approved_first_sync = Some((preview, choice));
        cx.notify();
        self.refresh();
    }

    pub fn list_hosts(&self, cx: &App) -> Task<Result<Vec<SyncedSettingsHost>>> {
        let server = self.server.clone();
        cx.background_spawn(async move {
            let identity = server.identity().context("not signed in")?;
            Ok(server.list_hosts(&identity).await?)
        })
    }

    pub fn rename_this_host(&mut self, label: String, cx: &mut Context<Self>) -> Task<Result<()>> {
        let server = self.server.clone();
        let renamed = self.run_between_cycles(cx, move |identity| async move {
            server.rename_host(&identity?, label).await?;
            Ok(())
        });
        Self::announce_hosts(renamed, cx)
    }

    /// Removes a device from its group. A group that loses its last device is deleted with
    /// its settings.
    pub fn remove_host(
        &mut self,
        host_system_id: String,
        cx: &mut Context<Self>,
    ) -> Task<Result<()>> {
        let server = self.server.clone();
        let removed = self.run_between_cycles(cx, move |identity| async move {
            server.remove_host(&identity?, &host_system_id).await?;
            Ok(())
        });
        Self::announce_hosts(removed, cx)
    }

    pub fn list_history(&self, cx: &App) -> Task<Result<ListSyncedSettingsHistoryResponse>> {
        let server = self.server.clone();
        cx.background_spawn(async move {
            let identity = server.identity().context("not signed in")?;
            Ok(server.list_history(&identity).await?)
        })
    }

    /// Writes an earlier version of the settings of `group_id`, the group whose history was
    /// listed, into the settings file.
    /// That is a local edit: it reaches the cloud with the next cycle that syncs.
    pub fn restore_revision(
        &mut self,
        group_id: String,
        version: u64,
        cx: &mut Context<Self>,
    ) -> Task<Result<()>> {
        let (server, fs, state_dir) =
            (self.server.clone(), self.fs.clone(), self.state_dir.clone());
        let mut async_cx = cx.to_async();
        self.run_between_cycles(cx, move |identity| async move {
            let (identity, _lock) =
                lock_action(identity, server.as_ref(), &fs, &state_dir, &async_cx).await?;
            let response = server.get_revision(&identity, version).await?;
            anyhow::ensure!(
                response.group_id == group_id,
                "this device moved to another sync group, open the history again"
            );
            let local_text = SettingsStore::load_settings(&fs).await?;
            let new_text = async_cx
                .background_spawn({
                    let local_text = local_text.clone();
                    async move {
                        let revision = response.revision;
                        restored_text(
                            DocumentSpec::user_settings(),
                            &local_text,
                            revision.schema_epoch,
                            &revision.doc,
                        )
                    }
                })
                .await?;
            anyhow::ensure!(
                replace_settings(&fs, &state_dir, local_text, new_text, &mut async_cx).await?,
                "the settings file changed in the meantime, try again"
            );
            Ok(())
        })
    }

    pub fn revert_conflict(
        &mut self,
        conflict: SyncConflict,
        cx: &mut Context<Self>,
    ) -> Task<Result<()>> {
        // A notification can outlive what it names: a dismissed conflict, or one of the
        // account before.
        if !self.conflicts().contains(&conflict) {
            return Task::ready(Err(anyhow!("this conflict is not listed anymore")));
        }
        let (server, fs, state_dir) =
            (self.server.clone(), self.fs.clone(), self.state_dir.clone());
        let (engine, mut async_cx) = (cx.weak_entity(), cx.to_async());
        self.run_between_cycles(cx, move |identity| async move {
            let _lock = lock_action(identity, server.as_ref(), &fs, &state_dir, &async_cx).await?;
            let forget_conflict = |async_cx: &mut AsyncApp| {
                engine.update(async_cx, |engine, cx| {
                    engine.conflicts.retain(|other| *other != conflict);
                    cx.notify();
                })
            };
            let local_text = SettingsStore::load_settings(&fs).await?;
            let new_text = async_cx
                .background_spawn({
                    let (local_text, conflict) = (local_text.clone(), conflict.conflict.clone());
                    async move {
                        let spec = DocumentSpec::user_settings();
                        reverted_text(spec, &local_text, &conflict)
                    }
                })
                .await?;
            let Some(new_text) = new_text else {
                forget_conflict(&mut async_cx)?;
                anyhow::bail!("this setting changed again, there is nothing to put back");
            };
            anyhow::ensure!(
                replace_settings(&fs, &state_dir, local_text, new_text, &mut async_cx).await?,
                "the settings file changed in the meantime, try again"
            );
            forget_conflict(&mut async_cx)
        })
    }

    /// Off shows at once, as a cycle that finds the switch off shows it, without the wait for
    /// the file to be read again.
    pub fn set_enabled(&mut self, is_enabled: bool, cx: &mut Context<Self>) -> Task<Result<()>> {
        if !is_enabled {
            self.finish_cycle(CycleEnd::Idle(SyncStatus::Off), None, cx);
        }
        let written = crate::set_sync_enabled(is_enabled, self.fs.clone(), cx);
        cx.spawn(async move |engine, cx| {
            let written = written.await;
            // Also after a failed write: the status must say what the file says.
            engine.update(cx, |engine, _| engine.refresh())?;
            written
        })
    }

    /// Erases the cloud copy and turns settings sync off on this device.
    pub fn erase_cloud_data(
        &mut self,
        scope: EraseScope,
        cx: &mut Context<Self>,
    ) -> Task<Result<()>> {
        let (server, fs) = (self.server.clone(), self.fs.clone());
        let async_cx = cx.to_async();
        let erased = self.run_between_cycles(cx, move |identity| async move {
            let group_id = match &scope {
                EraseScope::Account => None,
                EraseScope::Group(group_id) => Some(group_id.as_str()),
            };
            server.erase(&identity?, group_id).await?;
            let turned_off = async_cx.update(|cx| crate::set_sync_enabled(false, fs.clone(), cx));
            turned_off
                .await
                .context("the cloud copy is erased, but settings sync could not be turned off")
        });
        Self::announce_hosts(erased, cx)
    }

    pub(crate) fn handle_remote_changed(&mut self, group_id: &str, kind: &str, version: u64) {
        if kind == SYNCED_SETTINGS_KIND_SETTINGS {
            self.trigger(Trigger::Remote {
                group_id: group_id.to_owned(),
                version,
            });
        }
    }

    pub(crate) fn handle_remote_invalidated(&mut self, cx: &mut Context<Self>) {
        self.refresh();
        cx.emit(SettingsSyncEvent::HostsChanged);
    }

    fn trigger(&mut self, trigger: Trigger) {
        self.triggers.unbounded_send(trigger).ok();
    }

    /// Runs a change of the sync state or of the device list where no cycle overlaps it:
    /// a cycle that read the state before the change would act on, and store, the old one.
    /// The change is made for the account that is signed in now, or not at all: while it
    /// waits for a cycle to end, another account can sign in.
    fn run_between_cycles<Operation>(
        &mut self,
        cx: &mut Context<Self>,
        operation: impl FnOnce(Result<Identity>) -> Operation + 'static,
    ) -> Task<Result<()>>
    where
        Operation: Future<Output = Result<()>> + 'static,
    {
        let server = self.server.clone();
        let asked_as = server.identity();
        let (done, result) = oneshot::channel();
        self.trigger(Trigger::Operation(
            async move {
                let identity = match asked_as {
                    Some(identity) if server.identity().as_ref() == Some(&identity) => Ok(identity),
                    Some(_) => Err(anyhow!("the account changed meanwhile")),
                    None => Err(anyhow!("not signed in")),
                };
                done.send(operation(identity).await).ok();
            }
            .boxed_local(),
        ));
        cx.background_spawn(async move { result.await.context("settings sync has stopped")? })
    }

    /// Tells whoever shows the device list to read it again once `changed` has succeeded.
    fn announce_hosts(changed: Task<Result<()>>, cx: &mut Context<Self>) -> Task<Result<()>> {
        cx.spawn(async move |engine, cx| {
            changed.await?;
            engine.update(cx, |_, cx| cx.emit(SettingsSyncEvent::HostsChanged))
        })
    }

    async fn run(
        engine: WeakEntity<Self>,
        mut triggers: mpsc::UnboundedReceiver<Trigger>,
        cx: &mut AsyncApp,
    ) {
        let mut retry_delay = None;
        let mut is_restart = false;
        let mut wake = cx.background_executor().timer(RECONCILE_INTERVAL).fuse();
        loop {
            let mut pending = Vec::new();
            select_biased! {
                trigger = triggers.next() => match trigger {
                    Some(trigger) => pending.push(trigger),
                    None => return,
                },
                _ = wake => pending.push(Trigger::Refresh),
            }
            // Saves of a file and messages about one change come in bursts, and so do the
            // restarts that a file causes while it changes. Anything else is one event, and
            // often somebody waits for its result.
            let is_burst = pending
                .iter()
                .any(|trigger| matches!(trigger, Trigger::Local | Trigger::Remote { .. }));
            if is_burst || is_restart {
                cx.background_executor().timer(SYNC_DEBOUNCE).await;
            }
            while let Ok(trigger) = triggers.try_recv() {
                pending.push(trigger);
            }
            let mut cycle_triggers = Vec::new();
            for trigger in pending {
                match trigger {
                    Trigger::Operation(operation) => {
                        operation.await;
                        cycle_triggers.push(Trigger::Refresh);
                    }
                    trigger => cycle_triggers.push(trigger),
                }
            }

            let end = Self::run_cycle(&engine, &cycle_triggers, cx).await;
            // A trigger that needed no cycle does not postpone the next one.
            if matches!(end, CycleEnd::Skipped) {
                continue;
            }
            is_restart = matches!(end, CycleEnd::Restart);
            let Ok(next_retry_delay) =
                engine.update(cx, |engine, cx| engine.finish_cycle(end, retry_delay, cx))
            else {
                return;
            };
            retry_delay = next_retry_delay;
            wake = cx
                .background_executor()
                .timer(retry_delay.unwrap_or(RECONCILE_INTERVAL))
                .fuse();
        }
    }

    async fn run_cycle(
        engine: &WeakEntity<Self>,
        triggers: &[Trigger],
        cx: &mut AsyncApp,
    ) -> CycleEnd {
        let Ok((is_other_account, has_flag, identity, server, fs, state_dir)) =
            engine.update(cx, |engine, cx| {
                let identity = engine.server.identity();
                let account_id = identity.as_ref().map(|identity| identity.account_id);
                let is_other_account = engine.seen_account_id != account_id;
                if is_other_account {
                    engine.seen_account_id = account_id;
                    if is_of_an_account(&engine.status) {
                        engine.status = SyncStatus::Syncing;
                    }
                    engine.pending_decision = None;
                    engine.conflicts.clear();
                    engine.last_sync = None;
                    cx.notify();
                }
                (
                    is_other_account,
                    cx.has_flag::<SettingsSyncFeatureFlag>(),
                    identity,
                    engine.server.clone(),
                    engine.fs.clone(),
                    engine.state_dir.clone(),
                )
            })
        else {
            return CycleEnd::Skipped;
        };
        let local_text = match fs.load(paths::settings_file()).await {
            Ok(local_text) => Some(local_text),
            Err(error) if is_not_found(&error) => None,
            Err(error) => return CycleEnd::Failed(error.context("reading the settings file")),
        };
        let Ok((last_seen_text, last_sync, approved)) = engine.read_with(cx, |engine, _| {
            (
                engine.last_seen_text.clone(),
                engine.last_sync.clone(),
                engine.approved_first_sync.clone(),
            )
        }) else {
            return CycleEnd::Skipped;
        };
        let changed = triggers.iter().any(|trigger| match trigger {
            Trigger::Refresh | Trigger::Operation(_) => true,
            Trigger::Local => last_seen_text != local_text,
            // A device that has not synced in this run cannot tell its group's messages.
            Trigger::Remote { group_id, version } => last_sync
                .as_ref()
                .is_none_or(|last| last.group_id == *group_id && last.version < *version),
        });
        // An account that no cycle has run for gets one, whatever the trigger was.
        if !changed && !is_other_account {
            return CycleEnd::Skipped;
        }
        // Not before: a skipped cycle must not hide this text from the trigger that is for it.
        // What replaces a deleted file is not an edit of it: no text is seen then.
        let recorded = engine.update(cx, |engine, _| {
            engine.last_seen_text = local_text.clone();
        });
        if recorded.is_err() {
            return CycleEnd::Skipped;
        }

        let is_refresh = triggers
            .iter()
            .any(|trigger| matches!(trigger, Trigger::Refresh));
        // A Zed that does not sync this settings file now shows that at once, and does not
        // fail when the Zeds that sync hold the lock. With no sync to end and no schema
        // epoch to record, it takes no lock at all.
        let (step, state) = Self::next_step(
            &fs,
            &state_dir,
            local_text.clone(),
            identity.clone(),
            has_flag,
            cx,
        )
        .await;
        let end_without_sync = match step {
            CycleStep::End(end) if !(is_refresh && lacks_schema_epoch(&state)) => return end,
            CycleStep::End(end) => Some(end),
            CycleStep::EndSync => Some(CycleEnd::Idle(SyncStatus::Off)),
            CycleStep::Sync { .. } => None,
        };
        // Shown before the wait for the lock, with all that such an end takes off the
        // screen: the question, and what a sync that ended had found.
        let end_before_the_wait = match &end_without_sync {
            Some(CycleEnd::Idle(status)) => Some(CycleEnd::Idle(status.clone())),
            Some(CycleEnd::Stopped(reason)) => Some(CycleEnd::Stopped(reason.clone())),
            _ => None,
        };
        if let Some(end) = end_before_the_wait {
            let shown = engine.update(cx, |engine, cx| {
                engine.finish_cycle(end, None, cx);
            });
            if shown.is_err() {
                return CycleEnd::Skipped;
            }
        }

        // One cycle at a time on this settings file, also among the Zeds that share it: a
        // cycle reads the sync state and the file, and writes both, as one step. Two that
        // overlap leave a state that does not belong to the file, and the next sync then
        // takes values that the file got from the cloud for edits.
        let _lock = match lock_sync(&fs, &state_dir, cx).await {
            Ok(Some(lock)) => lock,
            Ok(None) => {
                let Some(end) = end_without_sync else {
                    return CycleEnd::Failed(anyhow!(LOCK_TAKEN));
                };
                // The lock was for the end of sync or for the record of the schema epoch:
                // that is no failure to show, and it is tried again at once, which waits
                // for the lock again.
                engine.update(cx, |engine, _| engine.refresh()).ok();
                return end;
            }
            Err(error) => return CycleEnd::Failed(error),
        };
        // Read again: while this cycle waited, another Zed may have written the file and
        // the state, and the text from before the lock would then count as an edit.
        let local_text = match fs.load(paths::settings_file()).await {
            Ok(local_text) => Some(local_text),
            Err(error) if is_not_found(&error) => None,
            Err(error) => return CycleEnd::Failed(error.context("reading the settings file")),
        };
        let recorded = engine.update(cx, |engine, _| {
            engine.last_seen_text = local_text.clone();
        });
        if recorded.is_err() {
            return CycleEnd::Skipped;
        }
        if is_refresh {
            cx.background_spawn({
                let (fs, state_dir) = (fs.clone(), state_dir.clone());
                async move { record_schema_epoch(fs.as_ref(), &state_dir).await }
            })
            .await;
        }
        let (step, mut state) =
            Self::next_step(&fs, &state_dir, local_text, identity, has_flag, cx).await;
        let mut stored_state = state.clone();
        let (local_text, identity) = match step {
            CycleStep::Sync {
                local_text,
                identity,
            } => (local_text, identity),
            CycleStep::End(end) => return end,
            CycleStep::EndSync => return Self::end_sync(fs.as_ref(), &state_dir, &state).await,
        };
        let started = engine.update(cx, |engine, cx| {
            engine.set_status(SyncStatus::Syncing, cx);
        });
        if started.is_err() {
            return CycleEnd::Skipped;
        }
        // The first use builds the settings schema, which is too slow for the main thread.
        let spec = cx
            .background_spawn(async { DocumentSpec::user_settings() })
            .await;
        let is_still_wanted = |cx: &mut AsyncApp| {
            engine
                .read_with(cx, |engine, cx| {
                    cx.has_flag::<SettingsSyncFeatureFlag>()
                        && engine.server.identity().as_ref() == Some(&identity)
                        && engine.approved_first_sync == approved
                })
                .unwrap_or(false)
        };

        let mut hosts = None;
        let mut was_busy = false;
        for attempt in 0..MAX_PUSH_ATTEMPTS {
            if attempt > 0 {
                let jitter = rand::rng().random_range(0..=PUSH_RETRY_MAX_JITTER_MILLIS);
                let delay = PUSH_RETRY_BACKOFF * attempt + Duration::from_millis(jitter);
                cx.background_executor().timer(delay).await;
            }
            if state.account_id != Some(identity.account_id) || !state.consented {
                return CycleEnd::Decision(PendingDecision::Consent {
                    cloud_copy_removed: state.account_id == Some(identity.account_id)
                        && state.cloud_copy_removed,
                });
            }
            // A newer Zed that shares this settings file may have migrated it: to this Zed the
            // migration looks like an edit, and uploading it would delete the settings that the
            // migration renamed from every device that runs this Zed.
            if state.schema_epoch > spec.schema_epoch {
                return CycleEnd::Stopped(StopReason::UpdateRequired);
            }
            let fetched = cx
                .background_spawn({
                    let (server, identity) = (server.clone(), identity.clone());
                    async move { server.fetch(&identity).await }
                })
                .await;
            let response = match fetched {
                Ok(response) => response,
                Err(error) => return CycleEnd::from(error),
            };
            let Some(group_id) = response.group_id else {
                if state.group_id.is_some() {
                    return Self::forget_cloud_copy(fs.as_ref(), &state_dir, &state).await;
                }
                return CycleEnd::Decision(PendingDecision::JoinGroup);
            };
            // The group was erased: its devices are in a new one.
            let is_cloud_copy_removed = state
                .group_id
                .as_ref()
                .is_some_and(|recorded_group_id| *recorded_group_id != group_id);
            if is_cloud_copy_removed {
                return Self::forget_cloud_copy(fs.as_ref(), &state_dir, &state).await;
            }
            state.group_id = Some(group_id.clone());
            // On disk before anything is asked or uploaded: when the group is erased while a
            // question waits, the device must find itself in a group that it does not know.
            let stored =
                store_changed_state(fs.as_ref(), &state_dir, &state, &mut stored_state).await;
            if let Err(error) = stored {
                return CycleEnd::Failed(error);
            }
            let remote = response.synced_settings;
            // A read that is older than what this device merged before is not the cloud's
            // state: merged, it would take the settings of this device back.
            let is_stale = state
                .base
                .as_ref()
                .zip(remote.as_ref())
                .is_some_and(|(base, remote)| remote.version < base.version);
            if is_stale {
                return CycleEnd::Failed(anyhow!(
                    "the cloud answered with an older version of the synced settings"
                ));
            }
            // An upload whose answer never came did reach the cloud, if the cloud holds that
            // version with that content. Who wrote the version proves nothing: another Zed
            // can sync under the system id of this one.
            let attempt_version = state.attempt.as_ref().map(|attempt| attempt.base.version);
            let stored_as_attempt_version = match (&remote, attempt_version) {
                (Some(remote), Some(version)) if remote.version == version => {
                    Some(remote.doc.clone())
                }
                (Some(remote), Some(version)) if remote.version > version => {
                    let fetched = cx
                        .background_spawn({
                            let (server, identity) = (server.clone(), identity.clone());
                            async move { server.get_revision(&identity, version).await }
                        })
                        .await;
                    match fetched {
                        Ok(response) if response.group_id == group_id => {
                            Some(response.revision.doc)
                        }
                        // The device changed its group since the fetch above.
                        Ok(_) => return CycleEnd::Restart,
                        // The cloud keeps a limited number of versions.
                        Err(ServerError::Rejected(message)) => {
                            log::info!("settings sync: no version {version} to compare: {message}");
                            None
                        }
                        Err(error) => return CycleEnd::from(error),
                    }
                }
                _ => None,
            };
            let is_attempt_stored = state
                .attempt
                .as_ref()
                .zip(stored_as_attempt_version.as_ref())
                .is_some_and(|(attempt, stored)| *stored == attempt.uploaded);
            if is_attempt_stored {
                state.base = state.attempt.take().map(|attempt| attempt.base);
            }

            let planned = cx
                .background_spawn({
                    let (group_id, local_text) = (group_id.clone(), local_text.clone());
                    let (base, remote, approved) =
                        (state.base.clone(), remote.clone(), approved.clone());
                    async move {
                        plan(PlanInput {
                            spec,
                            group_id: &group_id,
                            local_text: &local_text,
                            base: base.as_ref(),
                            remote: remote.as_ref(),
                            approved: approved.as_ref(),
                        })
                    }
                })
                .await;
            let plan = match planned {
                Ok(Plan::Sync(plan)) => plan,
                Ok(Plan::Choose(preview)) => {
                    return CycleEnd::Decision(PendingDecision::FirstSync(preview));
                }
                Err(error) => return CycleEnd::from(error),
            };
            // Asked before the settings file changes: the conflicts are announced right after.
            if !plan.conflicts.is_empty() && hosts.is_none() {
                hosts = Some(match server.list_hosts(&identity).await {
                    Ok(hosts) => hosts,
                    Err(error) => {
                        log::warn!("settings sync: conflicts name no device: {error:#}");
                        Vec::new()
                    }
                });
            }

            let version = if plan.upload {
                // The user may have turned sync off, edited the file or signed out meanwhile.
                let is_file_unchanged =
                    fs.load(paths::settings_file()).await.ok().as_ref() == Some(&local_text);
                if !is_still_wanted(cx) || !is_file_unchanged {
                    return CycleEnd::Restart;
                }
                let is_too_large = serde_json::to_vec(&plan.merged)
                    .is_ok_and(|document| document.len() > MAX_DOCUMENT_BYTES);
                if is_too_large {
                    return CycleEnd::Stopped(StopReason::TooLarge);
                }
                let base_version = remote.as_ref().map(|remote| remote.version);
                state.attempt = plan.agreed_base.map(|doc| SyncAttempt {
                    base: SyncBase {
                        version: base_version.unwrap_or(0) + 1,
                        schema_epoch: spec.schema_epoch,
                        doc,
                    },
                    uploaded: plan.merged.clone(),
                });
                let stored =
                    store_changed_state(fs.as_ref(), &state_dir, &state, &mut stored_state).await;
                if let Err(error) = stored {
                    return CycleEnd::Failed(error);
                }
                let body = UpdateSyncedSettingsBody {
                    kind: SYNCED_SETTINGS_KIND_SETTINGS.to_owned(),
                    group_id: group_id.clone(),
                    base_version,
                    schema_epoch: spec.schema_epoch,
                    doc: plan.merged.clone(),
                    exclusions: plan.exclusions,
                };
                let pushed = cx
                    .background_spawn({
                        let (server, identity) = (server.clone(), identity.clone());
                        async move { server.push(&identity, body).await }
                    })
                    .await;
                match pushed {
                    Ok(version) => version,
                    Err(ServerError::Conflict | ServerError::GroupChanged) => continue,
                    // Another change of the account runs, and the cloud did not look at
                    // this one: tried again like a lost race, but it is none.
                    Err(ServerError::Busy) => {
                        was_busy = true;
                        continue;
                    }
                    Err(error) => return CycleEnd::from(error),
                }
            } else {
                remote.as_ref().map_or(0, |remote| remote.version)
            };

            if !is_still_wanted(cx) {
                return CycleEnd::Restart;
            }
            let synced_text = match plan.new_local_text {
                Some(new_text) => {
                    let written =
                        replace_settings(&fs, &state_dir, local_text, new_text.clone(), cx).await;
                    match written {
                        Ok(true) => new_text,
                        Ok(false) => return CycleEnd::Restart,
                        Err(error) => {
                            return CycleEnd::Failed(error.context("writing synced settings"));
                        }
                    }
                }
                None => local_text,
            };
            state.attempt = None;
            state.base = Some(SyncBase {
                version,
                schema_epoch: spec.schema_epoch,
                doc: plan.merged,
            });
            let stored =
                store_changed_state(fs.as_ref(), &state_dir, &state, &mut stored_state).await;
            if let Err(error) = stored {
                return CycleEnd::Failed(error);
            }

            let hosts = hosts.as_deref().unwrap_or_default();
            let provenance = remote.map(|remote| remote.provenance).unwrap_or_default();
            let conflicts = plan
                .conflicts
                .into_iter()
                .map(|conflict| {
                    let system_id = changed_by(&provenance, &conflict.path);
                    let host = hosts
                        .iter()
                        .find(|host| Some(host.system_id.as_str()) == system_id);
                    SyncConflict {
                        changed_by: host.map(|host| host.label.clone()),
                        conflict,
                        version,
                    }
                })
                .collect();
            return CycleEnd::Synced {
                last_sync: LastSync {
                    group_id,
                    version,
                    at: SystemTime::now(),
                },
                synced_text,
                conflicts,
            };
        }
        // Only races that were all lost pause sync. A cycle that was also told to wait is
        // tried again soon.
        if was_busy {
            CycleEnd::from(ServerError::Busy)
        } else {
            CycleEnd::Stopped(StopReason::Contended)
        }
    }

    /// Reads the sync state, and tells what a cycle has to do with it and the settings file.
    async fn next_step(
        fs: &Arc<dyn Fs>,
        state_dir: &Path,
        local_text: Option<String>,
        identity: Option<Identity>,
        has_flag: bool,
        cx: &AsyncApp,
    ) -> (CycleStep, SyncState) {
        let (fs, state_dir) = (fs.clone(), state_dir.to_owned());
        cx.background_spawn(async move {
            // A file that is gone turns nothing on.
            let is_switched_on = local_text.as_deref().map_or(Ok(false), check_local);
            let state = load_state(fs.as_ref(), &state_dir).await;
            let has_synced = state.consented || state.base.is_some();
            let step = match (is_switched_on, local_text, identity) {
                (Ok(false), ..) | (_, None, _) if has_synced => CycleStep::EndSync,
                (Ok(false), ..) | (_, None, _) => CycleStep::End(CycleEnd::Idle(SyncStatus::Off)),
                // Whether a file that cannot be read turns sync on is unknown.
                // A device that synced it says what is wrong, any other device stays quiet.
                (Err(error), ..) if !matches!(error, PlanError::Invalid(_)) && !state.consented => {
                    CycleStep::End(CycleEnd::Idle(SyncStatus::Off))
                }
                (_, _, None) => CycleStep::End(CycleEnd::Idle(SyncStatus::SignedOut)),
                // The flags of an account arrive some time after the start, or not at all
                // while offline: their absence says nothing about what the user wants.
                // Without them nothing syncs, but the switch is read: off, it ends the sync
                // of this device, and on, it keeps the status within reach, and with it the
                // erasure of the cloud copy.
                _ if !has_flag => CycleStep::End(CycleEnd::Idle(SyncStatus::Unavailable)),
                // Zed reads a file that is not valid, so the switch is known to be on, and
                // so is what to fix.
                (Err(problem), ..) => CycleStep::End(CycleEnd::from(problem)),
                (Ok(true), Some(local_text), Some(identity)) => CycleStep::Sync {
                    local_text,
                    identity,
                },
            };
            (step, state)
        })
        .await
    }

    /// This device stops syncing this settings file: the switch is off or the file is gone.
    /// Consent and base go, so that turning sync on again asks, and compares the two sides
    /// like a first sync instead of taking what happened to the file since for edits.
    /// The stored state decides, not what this Zed did before: another Zed on the same
    /// settings file may have synced it since.
    async fn end_sync(fs: &dyn Fs, state_dir: &Path, state: &SyncState) -> CycleEnd {
        if (state.consented || state.base.is_some())
            && let Err(error) = store_state(fs, state_dir, &state.reset()).await
        {
            return CycleEnd::Failed(error);
        }
        CycleEnd::Idle(SyncStatus::Off)
    }

    /// A device that synced before lost its group or its group's settings: somebody erased
    /// them, or removed or moved the device. Uploading them again takes a new consent.
    async fn forget_cloud_copy(fs: &dyn Fs, state_dir: &Path, state: &SyncState) -> CycleEnd {
        let state = SyncState {
            cloud_copy_removed: true,
            ..state.reset()
        };
        match store_state(fs, state_dir, &state).await {
            Ok(()) => CycleEnd::Decision(PendingDecision::Consent {
                cloud_copy_removed: true,
            }),
            Err(error) => CycleEnd::Failed(error),
        }
    }

    fn finish_cycle(
        &mut self,
        end: CycleEnd,
        retry_delay: Option<Duration>,
        cx: &mut Context<Self>,
    ) -> Option<Duration> {
        let (status, decision) = match end {
            CycleEnd::Skipped => return retry_delay,
            CycleEnd::Restart => {
                self.trigger(Trigger::Refresh);
                return None;
            }
            CycleEnd::Idle(status) => {
                // No sync with the group now. Only the switch ends sync on this device:
                // unavailable, the conflicts stay listed.
                let had_last_sync = self.last_sync.take().is_some();
                let ended = status == SyncStatus::Off && !self.conflicts.is_empty();
                if ended {
                    self.conflicts.clear();
                }
                if ended || had_last_sync {
                    cx.notify();
                }
                (status, None)
            }
            // The cycle began before the answer was given.
            CycleEnd::Decision(PendingDecision::Consent { .. }) if self.is_consent_accepted => {
                return retry_delay;
            }
            CycleEnd::Decision(decision) => {
                // Whatever is asked, the settings are not in sync with a group now.
                if self.last_sync.take().is_some() {
                    cx.notify();
                }
                (SyncStatus::WaitingForDecision, Some(decision))
            }
            CycleEnd::Stopped(reason) => (SyncStatus::Stopped(reason), None),
            CycleEnd::Failed(error) => {
                log::error!("settings sync failed: {error:#}");
                self.set_status(SyncStatus::Failed(format!("{error:#}").into()), cx);
                return Some(retry_delay.map_or(RETRY_INITIAL_DELAY, |delay| {
                    (delay * 2).min(RETRY_MAX_DELAY)
                }));
            }
            CycleEnd::Synced {
                last_sync,
                synced_text,
                conflicts,
            } => {
                self.last_sync = Some(last_sync);
                self.last_seen_text = Some(synced_text);
                for conflict in conflicts {
                    // The values may be secrets, the path is not.
                    log::info!(
                        "settings sync: kept the synced value of {}, this device had another",
                        conflict.conflict.path
                    );
                    self.conflicts
                        .retain(|other| other.conflict.path != conflict.conflict.path);
                    self.conflicts.push(conflict);
                    cx.notify();
                }
                (SyncStatus::Synced, None)
            }
        };
        if self.pending_decision != decision {
            self.pending_decision = decision;
            cx.notify();
        }
        // A selection and an approval are for the question that is asked. Kept beyond it,
        // an approval would be carried out later without anything on screen that says so.
        // An approval that came while the cycle ran is for the next cycle, if it is for
        // the preview that this one ends with.
        let asked = match &self.pending_decision {
            Some(PendingDecision::FirstSync(preview)) => Some(preview),
            _ => None,
        };
        let approved = self
            .approved_first_sync
            .as_ref()
            .map(|(preview, _)| preview);
        if approved != asked {
            self.approved_first_sync = None;
        }
        let selected_for = self
            .first_sync_choice
            .as_ref()
            .map(|(group_id, _)| group_id);
        if selected_for != asked.map(|preview| &preview.group_id) {
            self.first_sync_choice = None;
        }
        self.set_status(status, cx);
        None
    }

    fn set_status(&mut self, status: SyncStatus, cx: &mut Context<Self>) {
        if self.status != status {
            self.status = status;
            cx.notify();
        }
    }
}

/// What the engine keeps between runs. It is safe to delete: the next cycle then asks again
/// and combines the two sides like a first sync.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct SyncState {
    pub account_id: Option<u32>,
    /// Whether that account agreed to upload this settings file, since sync was last turned on.
    pub consented: bool,
    /// Whether the consent ended because the cloud copy was removed outside this Zed.
    pub cloud_copy_removed: bool,
    /// The group that this device joined, and that `base` and `attempt` belong to.
    pub group_id: Option<String>,
    pub base: Option<SyncBase>,
    /// An upload whose answer no cycle has seen yet.
    pub attempt: Option<SyncAttempt>,
    /// The newest schema epoch of a Zed that ran on this settings file while it was synced.
    pub schema_epoch: u64,
}

/// What to take for the base once the cloud is known to hold `uploaded` as the base's version.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct SyncAttempt {
    pub base: SyncBase,
    pub uploaded: serde_json::Value,
}

impl SyncState {
    /// The state of a device that does not sync, for the same account.
    fn reset(&self) -> Self {
        Self {
            account_id: self.account_id,
            schema_epoch: self.schema_epoch,
            ..Self::default()
        }
    }
}

enum Trigger {
    Local,
    Remote {
        group_id: String,
        version: u64,
    },
    /// Anything else: the account, the hosts, a decision, the connection, a timer.
    Refresh,
    /// Runs before the next cycle, and is a reason for one.
    Operation(LocalBoxFuture<'static, ()>),
}

enum CycleEnd {
    Skipped,
    /// The settings file or the account changed while the cycle ran.
    Restart,
    Idle(SyncStatus),
    Decision(PendingDecision),
    Stopped(StopReason),
    Failed(anyhow::Error),
    Synced {
        last_sync: LastSync,
        synced_text: String,
        conflicts: Vec<SyncConflict>,
    },
}

/// What a cycle has to do with the settings file and the sync state as they are.
enum CycleStep {
    /// This Zed does not sync the file now and has no sync of it to end: nothing is written.
    End(CycleEnd),
    /// The switch is off or the file is gone, and the sync state says that it synced.
    EndSync,
    Sync {
        local_text: String,
        identity: Identity,
    },
}

impl From<PlanError> for CycleEnd {
    fn from(error: PlanError) -> Self {
        match error {
            PlanError::UpdateRequired => Self::Stopped(StopReason::UpdateRequired),
            PlanError::MigrationRequired => Self::Stopped(StopReason::MigrationRequired),
            PlanError::Unreadable(problem) => {
                Self::Stopped(StopReason::UnreadableSettings(problem.into()))
            }
            PlanError::Invalid(problem) => {
                Self::Stopped(StopReason::InvalidSettings(problem.into()))
            }
            PlanError::InvalidCloudCopy(problem) => {
                Self::Stopped(StopReason::Rejected(problem.into()))
            }
            PlanError::Other(error) => Self::Failed(error),
        }
    }
}

impl From<ServerError> for CycleEnd {
    fn from(error: ServerError) -> Self {
        match error {
            ServerError::Unavailable => Self::Idle(SyncStatus::Unavailable),
            ServerError::TooLarge => Self::Stopped(StopReason::TooLarge),
            ServerError::Rejected(message) => Self::Stopped(StopReason::Rejected(message.into())),
            ServerError::Conflict
            | ServerError::GroupChanged
            | ServerError::Busy
            | ServerError::Other(_) => Self::Failed(error.into()),
        }
    }
}

/// Edits the settings file in the queue that serializes every update of it.
/// Returns false, and writes nothing, when `edit` returns `None`.
pub(crate) async fn edit_settings_file(
    fs: &Arc<dyn Fs>,
    edit: impl FnOnce(&str) -> Result<Option<String>> + Send + 'static,
    cx: &mut AsyncApp,
) -> Result<bool> {
    let edited = Arc::new(OnceLock::new());
    let written = cx.update(|cx| {
        let edited = edited.clone();
        cx.global::<SettingsStore>()
            .update_settings_file_text(fs.clone(), move |current_text| {
                let new_text = edit(&current_text)?;
                edited.set(new_text.clone()).ok();
                new_text.context("the settings file needs no edit")
            })
    });
    match (written.await, edited.get().cloned()) {
        (Ok(Ok(())), _) => Ok(true),
        (Ok(Err(_)), Some(None)) => Ok(false),
        (Ok(Err(error)), Some(Some(new_text))) => {
            // The queue also fails for settings that Zed rejects, after it wrote the file.
            match fs.load(paths::settings_file()).await {
                Ok(text) if text == new_text => Ok(true),
                _ => Err(error),
            }
        }
        (Ok(Err(error)), None) => Err(error),
        (Err(_), _) => Err(anyhow!("the settings file update was dropped")),
    }
}

pub(crate) async fn load_state(fs: &dyn Fs, state_dir: &Path) -> SyncState {
    let Ok(text) = fs.load(&state_dir.join("state.json")).await else {
        return SyncState::default();
    };
    serde_json::from_str::<SyncState>(&text).unwrap_or_else(|error| {
        log::warn!("settings sync: starting over, the sync state is unreadable: {error}");
        SyncState::default()
    })
}

async fn store_changed_state(
    fs: &dyn Fs,
    state_dir: &Path,
    state: &SyncState,
    stored_state: &mut SyncState,
) -> Result<()> {
    if state != stored_state {
        store_state(fs, state_dir, state).await?;
        *stored_state = state.clone();
    }
    Ok(())
}

async fn store_state(fs: &dyn Fs, state_dir: &Path, state: &SyncState) -> Result<()> {
    let text = serde_json::to_string(state).context("serializing the sync state")?;
    write_file(fs, state_dir.join("state.json"), text)
        .await
        .context("writing the sync state")
}

/// Whether a status tells of the sync of the account that it was found for. That sync is
/// off, or not available, tells of no account: the next one reads the same until its first
/// cycle has an end.
fn is_of_an_account(status: &SyncStatus) -> bool {
    !matches!(status, SyncStatus::Off | SyncStatus::Unavailable)
}

fn lacks_schema_epoch(state: &SyncState) -> bool {
    (state.consented || state.base.is_some())
        && state.schema_epoch < DocumentSpec::user_settings_schema_epoch()
}

/// Leaves a note for the older versions of Zed that share a synced settings file, also when
/// this Zed does not sync: what its migrations do to the file is not theirs to upload.
async fn record_schema_epoch(fs: &dyn Fs, state_dir: &Path) {
    let mut state = load_state(fs, state_dir).await;
    let schema_epoch = DocumentSpec::user_settings_schema_epoch();
    if lacks_schema_epoch(&state) {
        state.schema_epoch = schema_epoch;
        if let Err(error) = store_state(fs, state_dir, &state).await {
            log::error!("settings sync: {error:#}");
        }
    }
}

async fn write_file(fs: &dyn Fs, path: PathBuf, text: String) -> Result<()> {
    if let Some(directory) = path.parent() {
        fs.create_dir(directory).await?;
    }
    fs.atomic_write(path, text).await
}

/// Replaces the settings file, and keeps what it held as the newest backup.
/// Returns false, and writes nothing, when the file no longer holds `expected_text`.
/// The caller holds the lock of [`lock_sync`].
async fn replace_settings(
    fs: &Arc<dyn Fs>,
    state_dir: &Path,
    expected_text: String,
    new_text: String,
    cx: &mut AsyncApp,
) -> Result<bool> {
    let backups_dir = state_dir.join(BACKUPS_DIR);
    if SettingsStore::load_settings(fs).await? != expected_text {
        return Ok(false);
    }

    // On disk before the settings file changes: a Zed that ends right after the write has
    // told nobody what the write replaced.
    let backup = |slot: usize| backups_dir.join(format!("settings.{slot}.json"));
    // A file that does not exist reads as Zed's initial settings: nothing to keep.
    let is_backed_up = !fs.is_file(paths::settings_file()).await
        || fs.load(&backup(0)).await.ok().as_ref() == Some(&expected_text);
    if !is_backed_up {
        // The oldest backup goes only when no slot is free.
        let mut free_slot = BACKUP_SLOTS - 1;
        for slot in 0..free_slot {
            if !fs.is_file(&backup(slot)).await {
                free_slot = slot;
                break;
            }
        }
        let options = RenameOptions {
            overwrite: true,
            ..RenameOptions::default()
        };
        for slot in (0..free_slot).rev() {
            fs.rename(&backup(slot), &backup(slot + 1), options).await?;
        }
        write_file(fs.as_ref(), backup(0), expected_text.clone())
            .await
            .context("keeping the settings file that a write would replace")?;
    }
    edit_settings_file(
        fs,
        move |current_text| Ok((current_text == expected_text).then_some(new_text)),
        cx,
    )
    .await
}

/// The lock of whoever reads the sync state or the settings file in order to write them: a
/// sync cycle from its first read to its last write, requests included, and an action
/// between cycles. Every Zed that syncs this settings file takes it. While one of them is in
/// a cycle, slow or stopped, the others do not sync: a cycle that syncs, and an action,
/// fail after the timeout and are tried again later.
/// Returns `None` when another Zed held the lock for all of the timeout.
async fn lock_sync(fs: &Arc<dyn Fs>, state_dir: &Path, cx: &AsyncApp) -> Result<Option<FileLock>> {
    wait_for_lock(fs.as_ref(), state_dir)
        .with_timeout(SYNC_LOCK_TIMEOUT, cx.background_executor())
        .await
        .ok()
        .transpose()
}

async fn wait_for_lock(fs: &dyn Fs, state_dir: &Path) -> Result<FileLock> {
    fs.create_dir(state_dir).await?;
    fs.lock_file(&state_dir.join(LOCK_FILE), FileLockKind::Exclusive)
        .await
}

/// Takes the lock for an action that reads or writes the sync state or the settings file,
/// before the first step of the action, as a cycle does. The account that asked for the
/// action may be gone after the wait.
async fn lock_action(
    identity: Result<Identity>,
    server: &dyn SettingsSyncServer,
    fs: &Arc<dyn Fs>,
    state_dir: &Path,
    cx: &AsyncApp,
) -> Result<(Identity, FileLock)> {
    let identity = identity?;
    let lock = lock_sync(fs, state_dir, cx).await?.context(LOCK_TAKEN)?;
    anyhow::ensure!(
        server.identity().as_ref() == Some(&identity),
        "the account changed meanwhile"
    );
    Ok((identity, lock))
}

/// What a Zed that is in the middle of a cycle on the same settings file holds.
#[cfg(any(test, feature = "test-support"))]
pub async fn lock_as_another_zed(fs: &dyn Fs, state_dir: &Path) -> Result<FileLock> {
    wait_for_lock(fs, state_dir).await
}

fn is_not_found(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
}
