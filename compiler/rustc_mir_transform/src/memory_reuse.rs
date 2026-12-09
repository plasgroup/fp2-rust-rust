use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;

use rustc_abi::FieldIdx;
use rustc_data_structures::fx::FxIndexMap;
use rustc_data_structures::graph::Successors;
use rustc_hir::def_id::LOCAL_CRATE;
use rustc_index::bit_set::DenseBitSet;
use rustc_middle::mir::{
    BasicBlock, BasicBlockData, Body, CastKind, Local, Operand, Place, ProjectionElem, Rvalue,
    SourceInfo, Terminator, TerminatorKind, UnwindAction,
};
use rustc_middle::ty::{Adt, Ty, TyCtxt};
use rustc_span::sym;
use tracing::trace;

use crate::pass_manager::PassPolicy;
use crate::patch::MirPatch;

pub(super) struct MemoryReuse;

impl<'tcx> crate::MirPass<'tcx> for MemoryReuse {
    fn policy(&self, _ctx: &crate::PassCtx<'_>) -> crate::pass_manager::PassPolicy {
        PassPolicy::optional(true)
    }

    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
        trace!("Running MemoryReuse on {:?}", body.source);
        if tcx.lang_items().maybe_uninit().is_none() {
            return;
        }

        let mut patch = MirPatch::new(body);

        let reuse_plans = make_reuse_plans(tcx, body, &mut patch);
        record_stats(tcx, body, &reuse_plans);
        let (normal_edge_drops, unwind_edge_drops) = make_extra_drop_lists(body, &reuse_plans);

        reuse_plans.iter().for_each(|reuse_plan| {
            reuse_update_for_plan(tcx, &mut patch, body, reuse_plan);
        });
        insert_extra_drops(body, &mut patch, normal_edge_drops, unwind_edge_drops);

        patch.apply(body);
    }
}

fn make_extra_drop_lists<'tcx>(
    body: &Body<'tcx>,
    reuse_plans: &[ReusePlan],
) -> (FxIndexMap<(BasicBlock, BasicBlock), Vec<Local>>, FxIndexMap<BasicBlock, Vec<Local>>) {
    let mut normal_edge_drops: FxIndexMap<(BasicBlock, BasicBlock), Vec<Local>> =
        Default::default();
    let mut unwind_edge_drops: FxIndexMap<BasicBlock, Vec<Local>> = Default::default();

    for plan in reuse_plans {
        if body.basic_blocks[plan.dealloc_site].terminator().unwind().is_some() {
            unwind_edge_drops.entry(plan.dealloc_site).or_default().push(plan.shell_local);
        }

        for bb in plan.liveset.iter() {
            if plan.alloc_sites.contains(&bb) {
                continue;
            }
            for succ in body.basic_blocks.successors(bb) {
                if !body.basic_blocks[succ].is_cleanup && !plan.liveset.contains(succ) {
                    let list = normal_edge_drops.entry((bb, succ)).or_default();
                    if !list.contains(&plan.shell_local) {
                        list.push(plan.shell_local);
                    }
                }
            }
            if body.basic_blocks[bb].terminator().unwind().is_some() {
                unwind_edge_drops.entry(bb).or_default().push(plan.shell_local);
            }
        }
    }
    (normal_edge_drops, unwind_edge_drops)
}

fn insert_extra_drops<'tcx>(
    body: &Body<'tcx>,
    patch: &mut MirPatch<'tcx>,
    normal_edge_drops: FxIndexMap<(BasicBlock, BasicBlock), Vec<Local>>,
    unwind_edge_drops: FxIndexMap<BasicBlock, Vec<Local>>,
) {
    for ((src, dest), shells) in normal_edge_drops {
        let source_info = body.basic_blocks[src].terminator().source_info;
        let chained_dest = make_drop_chain(patch, &shells, dest, false, source_info);
        patch.mutate_terminator(body, src, |t| {
            t.successors_mut(|s| {
                if *s == dest {
                    *s = chained_dest;
                }
            });
        });
    }

    for (src, shells) in unwind_edge_drops {
        let mut cur_unwind = None;
        patch.mutate_terminator(body, src, |t| {
            cur_unwind = t.unwind().copied();
        });
        let Some(unwind) = cur_unwind else {
            continue;
        };
        let final_cleanup = match unwind {
            UnwindAction::Cleanup(bb) => bb,
            UnwindAction::Continue => patch.resume_block(),
            UnwindAction::Terminate(reason) => patch.terminate_block(reason),
            UnwindAction::Unreachable => continue,
        };
        let source_info = body.basic_blocks[src].terminator().source_info;
        let chained_dest = make_drop_chain(patch, &shells, final_cleanup, true, source_info);
        patch.mutate_terminator(body, src, |t| {
            *t.unwind_mut().unwrap() = UnwindAction::Cleanup(chained_dest);
        });
    }
}

fn make_drop_chain<'tcx>(
    patch: &mut MirPatch<'tcx>,
    shells: &[Local],
    mut next_target: BasicBlock,
    is_cleanup: bool,
    source_info: SourceInfo,
) -> BasicBlock {
    for &shell in shells.iter().rev() {
        next_target = patch.new_block(BasicBlockData::new(
            Terminator {
                source_info,
                kind: TerminatorKind::Drop {
                    place: Place::from(shell),
                    target: next_target,
                    unwind: UnwindAction::Unreachable,
                    replace: false,
                    drop: None,
                },
            },
            is_cleanup,
        ));
    }
    next_target
}

struct ReusePlan {
    dealloc_site: BasicBlock,
    alloc_sites: Vec<BasicBlock>,
    liveset: DenseBitSet<BasicBlock>,
    shell_local: Local,
    ptr_local: Local,
}

fn make_reuse_plans<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    patch: &mut MirPatch<'tcx>,
) -> Vec<ReusePlan> {
    let cfg_size = body.basic_blocks.len();
    let mut reuse_plans = vec![];
    let mut reused_alloc_site = DenseBitSet::new_empty(cfg_size);
    let dominators = body.basic_blocks.dominators();

    let mut make_reuse_plan =
        |start: BasicBlock, ty: Ty<'tcx>, reused_alloc_site: &mut DenseBitSet<BasicBlock>| {
            // Find candidates: first allocation sites that can be reached from start block
            let mut candidates = DenseBitSet::new_empty(cfg_size);
            let mut target_queue = VecDeque::new();
            let mut visited = DenseBitSet::new_empty(cfg_size);
            target_queue.push_back(start);
            while !target_queue.is_empty() {
                let bb = target_queue.pop_front().unwrap();
                if visited.contains(bb) {
                    continue;
                };
                visited.insert(bb);
                let bb_data = &body.basic_blocks[bb];
                if bb_data.is_cleanup || !dominators.dominates(start, bb) {
                    continue;
                };
                if let Some(BoxNewInfo { .. }) =
                    extract_box_new_info_with_ty(tcx, body, bb_data.terminator(), ty)
                    && !reused_alloc_site.contains(bb)
                {
                    candidates.insert(bb);
                } else {
                    target_queue.append(&mut body.basic_blocks.successors(bb).collect());
                    continue;
                };
            }

            // Filter out the case that a candidate can reach another candidate without pass through deallocation site
            let mut reusable_sites: Vec<BasicBlock> = vec![];
            for candidate in candidates.iter() {
                target_queue.clear();
                visited.clear();
                target_queue.append(&mut body.basic_blocks.successors(candidate).collect());
                let mut valid = true;
                while !target_queue.is_empty() {
                    let bb = target_queue.pop_front().unwrap();
                    if bb == start || visited.contains(bb) {
                        continue;
                    };
                    if candidates.contains(bb) {
                        valid = false;
                        break;
                    }
                    visited.insert(bb);
                    let bb_data = &body.basic_blocks[bb];
                    if bb_data.is_cleanup {
                        continue;
                    };
                    target_queue.append(&mut body.basic_blocks.successors(bb).collect());
                }
                if valid {
                    reusable_sites.push(candidate);
                }
            }
            if reusable_sites.is_empty() {
                return None;
            }
            reusable_sites.iter().for_each(|reusable_site| {
                reused_alloc_site.insert(*reusable_site);
            });

            // Find out livesets, use them for finding out escape paths
            let mut liveset = DenseBitSet::new_empty(cfg_size);
            target_queue.clear();
            target_queue.append(&mut reusable_sites.iter().copied().collect());
            while !target_queue.is_empty() {
                let bb = target_queue.pop_front().unwrap();
                if liveset.contains(bb) || !dominators.is_reachable(bb) || bb == start {
                    continue;
                };
                liveset.insert(bb);
                target_queue
                    .append(&mut body.basic_blocks.predecessors()[bb].iter().copied().collect());
            }
            let source_info = body.basic_blocks[start].terminator().source_info;
            let shell_local = patch.new_temp(get_maybe_uninit_ty_of_box(tcx, ty), source_info.span);
            let ptr_local = patch.new_temp(get_ptr_ty_of_box(tcx, ty), source_info.span);

            Some(ReusePlan {
                dealloc_site: start,
                alloc_sites: reusable_sites,
                liveset,
                shell_local,
                ptr_local,
            })
        };

    for &bb in body.basic_blocks.reverse_postorder() {
        let bb_data = &body.basic_blocks[bb];
        if bb_data.is_cleanup {
            continue;
        }
        let Some(BoxDropInfo { ty, .. }) = extract_drop_terminator_of_box(body, tcx, bb) else {
            continue;
        };
        if let Some(reuse_plan) = make_reuse_plan(bb, ty, &mut reused_alloc_site) {
            reuse_plans.push(reuse_plan);
        }
    }
    reuse_plans
}

struct BoxNewInfo<'tcx> {
    arg: Operand<'tcx>,
    destination: Place<'tcx>,
    target: BasicBlock,
}

fn extract_box_new_info_with_ty<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    terminator: &Terminator<'tcx>,
    ty: Ty<'tcx>,
) -> Option<BoxNewInfo<'tcx>> {
    if let TerminatorKind::Call { func, args, destination, target, .. } = &terminator.kind
        && destination.ty(&body.local_decls, tcx).ty == ty
        && let Some((def_id, _)) = func.const_fn_def()
        && tcx.is_diagnostic_item(sym::box_new, def_id)
        && let [arg] = args
        && let Some(target) = target
    {
        Some(BoxNewInfo { arg: arg.node.clone(), destination: *destination, target: *target })
    } else {
        None
    }
}

struct BoxDropInfo<'tcx> {
    ty: Ty<'tcx>,
    place: Place<'tcx>,
}

fn extract_drop_terminator_of_box<'tcx>(
    body: &Body<'tcx>,
    tcx: TyCtxt<'tcx>,
    basic_block: BasicBlock,
) -> Option<BoxDropInfo<'tcx>> {
    let terminator = body.basic_blocks[basic_block].terminator();
    match terminator.kind {
        TerminatorKind::Drop { place, .. } => {
            let ty = place.ty(&body.local_decls, tcx).ty;
            if ty.is_box_global(tcx) { Some(BoxDropInfo { ty, place }) } else { None }
        }
        _ => None,
    }
}

fn reuse_update_for_plan<'tcx>(
    tcx: TyCtxt<'tcx>,
    mir_patch: &mut MirPatch<'tcx>,
    body: &Body<'tcx>,
    reuse_plan: &ReusePlan,
) {
    let alloc_sites = &reuse_plan.alloc_sites;
    let dealloc_site = reuse_plan.dealloc_site;
    let shell_local = reuse_plan.shell_local;
    let ptr_local = reuse_plan.ptr_local;
    let typing_env = body.typing_env(tcx);

    let Some(BoxDropInfo { ty: box_ty, place: drop_place }) =
        extract_drop_terminator_of_box(body, tcx, dealloc_site)
    else {
        unreachable!()
    };
    let inner_ty = get_inner_ty_of_box(box_ty);
    let ptr_ty = get_ptr_ty_of_box(tcx, box_ty);
    let shell_ty = get_maybe_uninit_ty_of_box(tcx, box_ty);

    let drop_replace_location = body.terminator_loc(dealloc_site);
    // Assign orginal box to the new temp
    mir_patch.add_assign(
        drop_replace_location,
        Place::from(shell_local),
        Rvalue::Cast(CastKind::Transmute, Operand::Move(drop_place), shell_ty),
    );

    // Transmute the box into ptr
    let Adt(adt, args) = shell_ty.kind() else { unreachable!() };
    let box_raw_ty =
        adt.non_enum_variant().fields[FieldIdx::ZERO].ty(tcx, *args).skip_normalization();
    let box_raw_place = Place::from(shell_local)
        .project_deeper(&[ProjectionElem::Field(FieldIdx::ZERO, box_raw_ty)], tcx);
    mir_patch.add_assign(
        drop_replace_location,
        Place::from(ptr_local),
        Rvalue::Cast(CastKind::BoxDerefTransmute, Operand::Copy(box_raw_place), ptr_ty),
    );

    // Mutate drop terminator
    let deref_ptr_place = Place::from(ptr_local).project_deeper(&[ProjectionElem::Deref], tcx);
    mir_patch.mutate_terminator(body, dealloc_site, |t| {
        let TerminatorKind::Drop { place, target, .. } = t else { unreachable!() };
        if inner_ty.needs_drop(tcx, typing_env) {
            *place = deref_ptr_place;
        } else {
            *t = TerminatorKind::goto(*target);
        }
    });

    for &allocation_site in alloc_sites {
        let alloc_basic_block = &body.basic_blocks[allocation_site];
        let Some(BoxNewInfo { arg, destination: alloc_destination, target: alloc_target }) =
            extract_box_new_info_with_ty(tcx, body, alloc_basic_block.terminator(), box_ty)
        else {
            unreachable!()
        };
        // Reuse assignment
        let alloc_replace_location = body.terminator_loc(allocation_site);
        mir_patch.add_assign(
            alloc_replace_location,
            deref_ptr_place,
            Rvalue::Use(arg, rustc_middle::mir::WithRetag::Yes),
        );

        // Assign to destination
        mir_patch.add_assign(
            alloc_replace_location,
            alloc_destination,
            Rvalue::Cast(CastKind::Transmute, Operand::Move(Place::from(shell_local)), box_ty),
        );

        // Modify allocation site terminator
        mir_patch.mutate_terminator(body, allocation_site, |t| {
            *t = TerminatorKind::goto(alloc_target);
        });
    }
}

// Panic when box_ty is not a box
fn get_inner_ty_of_box<'tcx>(box_ty: Ty<'tcx>) -> Ty<'tcx> {
    box_ty.boxed_ty().unwrap()
}

fn get_ptr_ty_of_box<'tcx>(tcx: TyCtxt<'tcx>, box_ty: Ty<'tcx>) -> Ty<'tcx> {
    Ty::new_mut_ptr(tcx, get_inner_ty_of_box(box_ty))
}

fn get_maybe_uninit_ty_of_box<'tcx>(tcx: TyCtxt<'tcx>, box_ty: Ty<'tcx>) -> Ty<'tcx> {
    let Some(maybe_uninit_did) = tcx.lang_items().maybe_uninit() else { unreachable!() };
    let maybe_uninit_ty = Ty::new_adt(
        tcx,
        tcx.adt_def(maybe_uninit_did),
        tcx.mk_args(&[get_inner_ty_of_box(box_ty).into()]),
    );
    let Adt(box_adt, box_args) = box_ty.kind() else { unreachable!() };
    let mut shell_box_args: Vec<_> = box_args.iter().collect();
    shell_box_args[0] = maybe_uninit_ty.into();
    Ty::new_adt(tcx, *box_adt, tcx.mk_args(&shell_box_args))
}

fn stats_file_path() -> Option<&'static PathBuf> {
    static STATS_PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    STATS_PATH.get_or_init(|| std::env::var_os("RU_STATS_FILE").map(PathBuf::from)).as_ref()
}

fn record_stats<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, reuse_plans: &[ReusePlan]) {
    let Some(path) = stats_file_path() else {
        return;
    };

    let mut box_news = 0usize;
    let mut box_drops = 0usize;
    for (bb, bb_data) in body.basic_blocks.iter_enumerated() {
        if bb_data.is_cleanup {
            continue;
        }
        if extract_drop_terminator_of_box(body, tcx, bb).is_some() {
            box_drops += 1;
        } else if let TerminatorKind::Call { func, .. } = &bb_data.terminator().kind
            && let Some((def_id, _)) = func.const_fn_def()
            && tcx.is_diagnostic_item(sym::box_new, def_id)
        {
            box_news += 1;
        }
    }
    let reuse_plans_cnt = reuse_plans.len();
    let reused_allocs_cnt: usize = reuse_plans.iter().map(|p| p.alloc_sites.len()).sum();
    let crate_name = tcx.crate_name(LOCAL_CRATE);

    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let line =
            format!("{crate_name},{box_news},{box_drops},{reuse_plans_cnt},{reused_allocs_cnt}\n");
        let _ = file.write_all(line.as_bytes());
    }
}
