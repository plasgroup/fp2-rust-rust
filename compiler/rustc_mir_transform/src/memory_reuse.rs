use rustc_middle::{mir::{LocalDecl, Operand, Place, Rvalue, Statement, StatementKind}, ty::TyCtxt};
use tracing::trace;

use crate::pass_manager::PassPolicy;


pub(super) struct MemoryReuse;

impl<'tcx> crate::MirPass<'tcx> for MemoryReuse {
    fn policy(&self, _ctx: &crate::PassCtx<'_>) -> crate::pass_manager::PassPolicy {
        PassPolicy::Required
    }

    fn run_pass(&self, tcx: TyCtxt<'tcx>, body: &mut rustc_middle::mir::Body<'tcx>) {
        trace!("Running MemoryReuse on {:?}", body.source);
        let mut append_info = None;
        for (bb_id, bb) in body.basic_blocks.iter_enumerated() {
            for (stmt_id, stmt) in bb.statements.iter().enumerate() {
                if let StatementKind::Assign(ref assign) = stmt.kind {
                    let (_, rvalue) = &**assign;
                    if let Rvalue::Use(Operand::Copy(place), _) = rvalue {
                        append_info = Some((
                            bb_id,
                            stmt_id,
                            rvalue.ty(&body.local_decls, tcx),
                            stmt.source_info,
                            *place,
                        ));
                        break;
                    }
                }
            }
            if append_info.is_some() { break; }
        }
        if let Some((bb_id, stmt_id, ty, source_info, place)) = append_info {
            let local = body.local_decls.push(LocalDecl::new(ty, source_info.span));
            let new_stmt = Statement::new(source_info, StatementKind::Assign(
                Box::new((Place::from(local), Rvalue::Use(Operand::Copy(place), rustc_middle::mir::WithRetag::No)))
            ));
            body.basic_blocks_mut().get_mut(bb_id).unwrap().statements.insert(stmt_id + 1, new_stmt);
        }
    }
}