import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionQueueClock
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionReadyKey
import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerKeyMatrixClock

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.MVM AdvancedEncryption.ExpLUT.Prog Majorant

-- Stable instruction sequences can be grouped before tracing an appended word.
local syntax "queue_cert" : tactic
macro_rules
  | `(tactic| queue_cert) => `(tactic| first
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | (refine Certificate.seq ?_ ?_ ?_ <;> first | decide +kernel | queue_cert)
    | (refine Certificate.rep _ ?_ ?_ <;> first | decide +kernel | queue_cert))

/-- The queue scans used by a simulated slab. Each entry appends a ring
word or a template-sized row regardless of the incoming queue length. -/
def rotate : Certificate seRotC := by queue_cert
def scale : Certificate seScaleC := by queue_cert
def addHead : Certificate seAddHC := by queue_cert
def addFirst : Certificate seAdd0C := by queue_cert
def addAt : Certificate seAddTC := by queue_cert
def countEntries : Certificate seCntC := by queue_cert
def autEntries : Certificate (.rep seC seAutE) := by queue_cert
def sumEntries : Certificate (.rep seC seSumE) := by queue_cert

theorem append_loop_width (cnt dst src : Fin 64) (different : dst ≠ src) (v : Widths) :
    Out (.rep cnt (.app dst src)) v (tR dst) ≤ v (tR dst)+v (tR cnt)*v (tR src) := by
  let step := XProg.loopStepT (tR cnt) (compile (.app dst src))
  have bound (j : ℕ) : (step^[j] v) (tR dst) ≤ v (tR dst)+j*v (tR src) ∧
      (step^[j] v) (tR src) ≤ v (tR src) := by
    induction j with
    | zero => simp
    | succ j ih =>
      let u := step^[j] v
      let x := tailB (tR cnt) u
      have down := tailB_le (tR cnt) u
      have cap := append_register_clock dst src x (M := supB x + supB x)
        (fun i => (le_supB _ i).trans (Nat.le_add_right ..)) (Nat.add_le_add (le_supB ..) (le_supB ..))
      have hx := (down (tR src)).trans ih.2
      rw [Function.iterate_succ_apply']
      refine ⟨cap.2.2.trans ((Nat.add_le_add ((down _).trans ih.1) hx).trans_eq
        (by rw [Nat.succ_mul,Nat.add_assoc])),?_⟩
      exact (XProg.lenBoundT_of_preserves _ _ (preserves_compile (.app dst src) src
        (by simp [Code.writes,different])) x).le.trans hx
  change (Finset.range (v (tR cnt)+1)).sup _ ≤ _
  exact Finset.sup_le fun j hj => (bound j).1.trans (Nat.add_le_add_left
    (Nat.mul_le_mul_right _ (Nat.le_of_lt_succ (Finset.mem_range.mp hj))) _)

theorem entry_count (v : Widths) : Out seCntC v (tR seC) ≤ v (tR rTW)*v (tR rT2K) := by
  let pre := Code.seq (.clr seC) (.cp seE rTW)
  let x := Out pre v
  have cnt : x (tR seE) = v (tR rTW) := register_width pre (tR seE) (tR rTW) (by decide +kernel) v
  have size : x (tR rT2K) = v (tR rT2K) := register_width pre (tR rT2K) (tR rT2K) (by decide +kernel) v
  have zero : x (tR seC) = 0 := by
    rw [show x (tR seC) = Out (.clr seC) v (tR seC) from
      register_width (.cp seE rTW) _ _ (by decide +kernel) _]
    rfl
  exact (append_loop_width seE seC rT2K (by decide) x).trans (by rw [zero,cnt,size,Nat.zero_add])

private def countedEntries {p : Code} (body : Certificate p)
    (reads : body.ports.all (fun i => i == tR seC || i == 37) = true) :
    Certificate (.seq seCntC p) := by
  let deps := countEntries.ports ++ [tR rTW,tR rT2K,37]
  refine ⟨deps,?_⟩
  have start : Scan seCntC (Small deps) := by
    obtain ⟨g,c,h⟩ := countEntries.scan
    exact ⟨g,c,fun L M v hv => h L M v (fun i hi => hv i (List.mem_append_left _ hi))⟩
  apply start.seq body.scan (arg.add (arg.mul arg))
  intro L v hv i hi
  have read := Bool.or_eq_true_iff.mp (List.all_eq_true.mp reads i hi)
  rcases read with h | h <;> replace h := beq_iff_eq.mp h <;> subst i
  · exact (entry_count v).trans ((Nat.mul_le_mul (hv _ (by simp [deps])) (hv _ (by simp [deps]))).trans
      (Nat.le_add_left ..))
  · exact (register_width seCntC 37 37 (by decide +kernel) v).le.trans ((hv _ (by simp [deps])).trans (Nat.le_add_right ..))

def autPass : Certificate seAutPass := countedEntries autEntries (by decide +kernel)
def automorphisms : Certificate seAutC := Certificate.rep _ autPass (by decide +kernel)
def sumRows : Certificate seSumC :=
  countedEntries (Certificate.seq (Certificate.stable (.clr seAcc) (by decide +kernel)) sumEntries
    (by decide +kernel)) (by decide +kernel)

def multiplyPublic : Certificate mulPKC := by queue_cert
def multiplyGadget : Certificate ginvMulC := by queue_cert
def matrixAdd : Certificate matAddC := by queue_cert
def mapRows : Certificate seMapC := by queue_cert

def gadgetAdd : Certificate agC := by
  let deps : List (Fin 105) := [37,tR rAl,tR rTK,tR rT4K,tR rTKNK]
  refine ⟨deps,?_⟩
  obtain ⟨w,cert⟩ := key_gadget_and_add_bounds true
  let grow := (lit 4).mul ((arg.add (lit 1)).mul arg)
  refine ⟨grow,((lit w).mul ((arg.add (lit 1)).add (lit 1))).mul
    (((arg.add grow).add (lit 1)).pow 4),?_⟩
  intro L M v h fit
  have small (i) (mem : i ∈ deps) := h i mem
  have tk := small (tR rTK) (by simp [deps])
  have four := small (tR rT4K) (by simp [deps])
  have blank := small (tR rTKNK) (by simp [deps])
  have reserve : L ≤ (L+1)*L := Nat.le_mul_of_pos_left L (Nat.succ_pos _)
  obtain ⟨time,space⟩ := cert (M+grow.eval L) (L+1) L v (fun i => (fit i).trans (Nat.le_add_right ..))
    (small 37 (by simp [deps])) (small (tR rAl) (by simp [deps])) (tk.trans (Nat.le_succ _))
    (four.trans (by omega)) (blank.trans reserve) (Nat.le_add_left ..)
  exact ⟨time.trans (Nat.mul_le_mul (Nat.mul_le_mul_left w (by change L+1+1 ≤ M+L+1+1; omega))
    (Nat.pow_le_pow_left (Nat.add_le_add_right (Nat.add_le_add (Nat.le_add_right ..)
      (grow.mono (Nat.le_add_left ..))) _) _)),space⟩

-- Reuse certificates for the composed passes when a larger block contains
-- a matrix loop or a computed entry counter.
local syntax "slab_cert" : tactic
macro_rules
  | `(tactic| slab_cert) => `(tactic| first
    | with_reducible exact automorphisms | with_reducible exact sumRows | with_reducible exact multiplyPublic | with_reducible exact multiplyGadget
    | with_reducible exact mapRows | with_reducible exact addFirst | with_reducible exact addAt | with_reducible exact scale | with_reducible exact matrixAdd
    | exact Certificate.stable _ (by decide +kernel)
    | exact Certificate.append _ _
    | (refine Certificate.seq ?_ ?_ ?_ <;> first | decide +kernel | slab_cert)
    | (refine Certificate.rep _ ?_ ?_ <;> first | decide +kernel | slab_cert))

set_option maxHeartbeats 1200000 in
private def chainA : Certificate seSA := by unfold seSA; slab_cert
set_option maxHeartbeats 1200000 in
private def chainB : Certificate seSB := by unfold seSB; slab_cert
private def chainD : Certificate seSD := by unfold seSD; slab_cert
set_option maxHeartbeats 1200000 in
private def chainE : Certificate seSE := by unfold seSE; slab_cert
private def chainG : Certificate seSG := by unfold seSG; slab_cert
set_option maxHeartbeats 1200000 in
def chainStep : Certificate seAutStep := by
  unfold seAutStep
  exact Certificate.seq chainA (Certificate.seq chainB (Certificate.seq chainD
    (Certificate.seq chainE chainG (by decide +kernel)) (by decide +kernel)) (by decide +kernel)) (by decide +kernel)

set_option maxHeartbeats 1200000 in
private def pre1 : Certificate sePre1 := by unfold sePre1; slab_cert
set_option maxHeartbeats 1200000 in
private def pre2 : Certificate sePre2 := by unfold sePre2; slab_cert
private def pre3 : Certificate sePre3 := by unfold sePre3; slab_cert
def initializeStep : Certificate seSlabPre :=
  Certificate.seq pre1 (Certificate.seq pre2 pre3 (by decide +kernel)) (by decide +kernel)

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup.QueueClock
