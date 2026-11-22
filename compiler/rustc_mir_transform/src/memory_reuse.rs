use std::collections::VecDeque;

use rustc_abi::FieldIdx;
use rustc_data_structures::fx::{FxBuildHasher, FxHashSet};
use rustc_middle::{mir::{CastKind, LocalDecl, Operand, Place, ProjectionElem, Rvalue, Statement, StatementKind, Terminator, TerminatorKind, WithRetag}, ty::{Ty, TyCtxt}};
use rustc_span::sym;
use tracing::trace;

use crate::pass_manager::PassPolicy;


pub(super) struct MemoryReuse;

impl<'tcx> crate::MirPass<'tcx> for MemoryReuse {
    fn policy(&self, _ctx: &crate::PassCtx<'_>) -> crate::pass_manager::PassPolicy {
        PassPolicy::Required
    }

    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut rustc_middle::mir::Body<'tcx>) {
        trace!("Running MemoryReuse on {:?}", body.source);
        let mut drop_info = None;
        for bb_id in body.basic_blocks.reverse_postorder() {
            let bb = &body.basic_blocks[*bb_id];
            if bb.is_cleanup { continue; }
            match bb.terminator().kind {
                TerminatorKind::Drop {
                    place,
                    target,
                    unwind,
                    replace,
                    drop,
                } if place.ty(&body.local_decls, tcx).ty.is_box() => {
                    drop_info = Some((*bb_id, place, target, unwind, replace, drop));
                    break;
                }
                _ => (),
            }
        }
        let Some((block_id, place, target, unwind, replace, drop)) = drop_info else { return; };
        let ty = place.ty(&body.local_decls, tcx).ty;
        let inner_ty = ty.boxed_ty().unwrap();
        let ptr_ty = Ty::new_mut_ptr(tcx, inner_ty);
        let mut next_blocks = VecDeque::new();
        let mut visited_blocks = FxHashSet::with_hasher(FxBuildHasher);
        next_blocks.push_back(target);
        let mut new_info = None;
        while !next_blocks.is_empty() {
            let block_id = next_blocks.pop_front().unwrap();
            if visited_blocks.contains(&block_id) { continue; }
            visited_blocks.insert(block_id);
            let block = &body.basic_blocks[block_id];
            if block.is_cleanup { continue; }
            let terminator = block.terminator();
            if let TerminatorKind::Call {
                func,
                args,
                destination,
                target,
                ..
            } = &terminator.kind
                && destination.ty(&body.local_decls, tcx).ty == ty 
                && let Some((def_id, _)) = func.const_fn_def()
                && tcx.is_diagnostic_item(sym::box_new, def_id)
                && let [arg] = args
                && let Some(target) = target
            {
                new_info = Some((arg, destination.clone(), *target, block_id));
                break;
            } else {
                next_blocks.append(&mut terminator.successors().filter(|bb| !visited_blocks.contains(bb)).collect());
            };
        }
        let Some((arg, destination, new_target, new_block_id)) = new_info else { return; };

        let drop_source_info = body.basic_blocks[block_id].terminator().source_info.clone();
        let new_local = body.local_decls.push(LocalDecl::new(ty, drop_source_info.span));
        let tmp_assign = Statement::new(
            drop_source_info.clone(), 
            StatementKind::Assign(
                Box::new((
                    Place::from(new_local),
                    Rvalue::Use(Operand::Move(place), WithRetag::Yes),
                ))
            ),
        );
        let ptr_local = body.local_decls.push(LocalDecl::new(ptr_ty, drop_source_info.span));
        let box_raw_place = Place::from(new_local).project_to_field(FieldIdx::ZERO, &body.local_decls, tcx);
        let transmute_assign = Statement::new(
            drop_source_info.clone(),
            StatementKind::Assign(
                Box::new((
                    Place::from(ptr_local),
                    Rvalue::Cast(CastKind::BoxDerefTransmute, Operand::Copy(box_raw_place), ptr_ty),
                ))
            )
        );
        
        let new_source_info = body.basic_blocks[new_block_id].terminator().source_info.clone();
        let deref_ptr_place = Place::from(ptr_local).project_deeper(&[ProjectionElem::Deref], tcx);
        let reuse_assign = Statement::new(
            new_source_info.clone(),
            StatementKind::Assign(
                Box::new((
                    deref_ptr_place,
                    Rvalue::Use(arg.node.clone(), WithRetag::Yes),
                ))
            ),
        );
        let final_assign = Statement::new(
            new_source_info.clone(),
            StatementKind::Assign(
                Box::new((
                    destination,
                    Rvalue::Use(Operand::Move(Place::from(new_local)), WithRetag::Yes),
                ))
            ),
        );

        body.basic_blocks_mut()[block_id].statements.push(tmp_assign);
        body.basic_blocks_mut()[block_id].statements.push(transmute_assign);
        *body.basic_blocks_mut()[block_id].terminator_mut() = Terminator {
            source_info: drop_source_info.clone(),
            kind: TerminatorKind::Drop { place: deref_ptr_place, target, unwind, replace, drop },
        };

        body.basic_blocks_mut()[new_block_id].statements.push(reuse_assign);
        body.basic_blocks_mut()[new_block_id].statements.push(final_assign);
        *body.basic_blocks_mut()[new_block_id].terminator_mut() = Terminator {
            source_info: new_source_info,
            kind: TerminatorKind::goto(new_target),
        }

    }
}