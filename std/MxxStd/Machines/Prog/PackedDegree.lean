import MxxStd.Machines.Prog.StableDegree

/-! Degree certificates for flattened programs. Each tape has a 16-bit field:
the highest set bit bounds its degree. Union joins two layouts in one kernel
operation, including at loop headers. The scan cost always includes the full bank. -/
namespace SigabaNeo.Tape.Prog.PackedDegree
open SigabaNeo StableDegree

def field (s j : ℕ) := (s >>> (16*j)) % 2^16
def write (s j v : ℕ) := s ^^^ ((field s j ^^^ v) <<< (16*j))
def grade (m s j : ℕ) := min m (field s j).log2

private theorem field_bit (s j a : ℕ) :
    (field s j).testBit a = (decide (a < 16) && s.testBit (16*j+a)) := by
  simp only [field,Nat.testBit_mod_two_pow,Nat.testBit_shiftRight]

theorem field_write (s i v j : ℕ) (hv : v < 2^16) :
    field (write s i v) j = if j = i then v else field s j := by
  apply Nat.eq_of_testBit_eq
  intro b
  by_cases hb : b < 16
  · simp only [field_bit,decide_eq_true hb,Bool.true_and,write,Nat.testBit_xor,Nat.testBit_shiftLeft]
    by_cases eq : j = i
    · subst j
      simp [hb]
    · rw [ite_eq_right eq,field_bit]
      by_cases lt : j < i
      · simp [show ¬16*i ≤ 16*j+b by omega,hb]
      · have off : 16 ≤ 16*j+b-16*i := by omega
        have zero : v.testBit (16*j+b-16*i) = false :=
          Nat.testBit_lt_two_pow (hv.trans_le (Nat.pow_le_pow_right (by decide) off))
        simp [show ¬16*j+b-16*i < 16 by omega,zero,hb]
  · have zero : v.testBit b = false :=
      Nat.testBit_lt_two_pow (hv.trans_le (Nat.pow_le_pow_right (by decide) (by omega)))
    split <;> simp [field_bit,hb,zero]

private theorem field_union (a b i : ℕ) :
    field (a ||| b) i = field a i ||| field b i := by
  apply Nat.eq_of_testBit_eq
  intro j
  simp only [field_bit,Nat.testBit_or]
  cases decide (j < 16) <;> simp

private theorem left_join (m a b i : ℕ) : grade m a i ≤ grade m (a ||| b) i := by
  unfold grade; rw [field_union]; apply min_le_min_left; simp only [Nat.log2_eq_log_two]; exact Nat.log_mono_right Nat.left_le_or

private theorem right_join (m a b i : ℕ) : grade m b i ≤ grade m (a ||| b) i := by
  rw [Nat.or_comm]; exact left_join ..

/-- Uniform input constant is shared by all tapes, so copy and join incur no
constant-factor drift as the loop count grows. -/
private abbrev Layout (k m s : ℕ) : Fin k → ℕ := fun i => grade m s i.val
private abbrev Valid {k} (p : Prog k) (m s out d : ℕ) :=
  Bound (.prog p) (Layout k m s) (Layout k m out) d

private def forward (p : Prim k) (s : ℕ) : ℕ :=
  match p with
  | .clear i | .pop _ i => write s i.val 0
  | .copy i j => write s i.val (field s j.val)
  | _ => s

private theorem prim_eq (m s : ℕ) (p : Prim k) :
    Layout k m (forward p s) = StableDegree.primitive p (Layout k m s) := by
  funext t
  cases p <;> simp only [forward,StableDegree.primitive,Layout,grade,Function.update_apply,Fin.ext_iff]
  all_goals first | rfl | (rw [field_write _ _ _ _ (by first | decide | exact Nat.mod_lt _ (by decide))]
                           ; split <;> simp_all [field])

private theorem max_width (k m s : ℕ) : supB (Layout k m s) ≤ m := Finset.sup_le fun _ _ => min_le_left ..

private abbrev Summary := ℕ × ℕ -- output layout and clock degree

private def fixLoop (run : ℕ → Option Summary) : ℕ → ℕ → Option Summary
  | 0,_ => none
  | fuel+1,v => do
    let (o,d) ← run v
    let w := v ||| o
    if w == v then return (v,d) else fixLoop run fuel w

/-- The interpreter rejects growing primitives or loops with an unverified invariant. -/
def analyze (m fuel : ℕ) : Prog k → ℕ → Option Summary
  | .prim p,s => if p.noGrowB then some (forward p s,m) else none
  | .coin _,_ => none
  | .seq p q,s => do
    let (v,d) ← analyze m fuel p s
    let (u,e) ← analyze m fuel q v
    return (u,max d e)
  | .ifBit _ p q,s | .ifBlank _ p q,s => do
    let (v,d) ← analyze m fuel p s
    let (u,e) ← analyze m fuel q s
    return (v ||| u,max d e)
  | .loop i p,s => do
    let (v,d) ← fixLoop (analyze m fuel p) fuel s
    return (v,grade m s i.val + max m d)

private theorem invariant {run : ℕ → Option Summary} {v out d : ℕ} (fuel : ℕ)
    (h : fixLoop run fuel v = some (out,d)) :
    (∀ m i, grade m v i ≤ grade m out i) ∧ ∃ o, run out = some (o,d) ∧ out ||| o = out := by
  induction fuel generalizing v with
  | zero => simp [fixLoop] at h
  | succ k ih =>
    cases hr : run v with
    | none => simp [fixLoop,hr] at h
    | some p =>
      rcases p with ⟨u,a⟩
      simp only [fixLoop,hr] at h
      change (if v ||| u == v then some (v,a) else fixLoop run k (v ||| u)) = some (out,d) at h
      split at h
      · rename_i hs
        cases h
        exact ⟨fun _ _ => le_rfl, u,hr,beq_iff_eq.mp hs⟩
      · obtain ⟨walk,good⟩ := ih h
        exact ⟨fun m i => (left_join m v u i).trans (walk m i),good⟩

private theorem enlarge {p : XProg k} {s o u : StableDegree.State k} {d e} (h : Bound p s o d)
    (hu : o ≤ u) (hd : d ≤ e) : Bound p s u e := by
  intro C hC
  obtain ⟨f,hf,data⟩ := h C hC
  exact ⟨f,hf.weaken hd,fun n l fit => ⟨(data n l fit).1,fun i =>
    ((data n l fit).2 i).trans (eval_mono C n (hu i))⟩⟩

theorem sound (m fuel : ℕ) (p : Prog k) (s o d : ℕ) (h : analyze m fuel p s = some (o,d)) :
    Valid p m s o d := by
  induction p generalizing s o d with
  | prim p =>
    simp only [analyze] at h
    split at h
    · rename_i ng
      cases h
      rw [show Valid (.prim p) m s (forward p s) m = Bound (.prog (.prim p))
        (Layout k m s) (primitive p (Layout k m s)) m by unfold Valid; rw [prim_eq]]
      exact enlarge (resultPrim p _ ng) le_rfl (max_width ..)
    · contradiction
  | coin => contradiction
  | seq p q ip iq =>
    cases ha : analyze m fuel p s with
    | none => simp [analyze,ha] at h
    | some a =>
      obtain ⟨v,t⟩ := a
      cases hb : analyze m fuel q v with
      | none => simp [analyze,ha,hb] at h
      | some b =>
        obtain ⟨w,u⟩ := b
        simp [analyze,ha,hb] at h
        obtain ⟨rfl,rfl⟩ := h
        exact resultSeq (p := .prog p) (q := .prog q) ⟨t,_,ip _ _ _ ha⟩ ⟨u,_,iq _ _ _ hb⟩
  | ifBit i p q ip iq | ifBlank i p q ip iq =>
    cases ha : analyze m fuel p s with
    | none => simp [analyze,ha] at h
    | some a =>
      obtain ⟨v,t⟩ := a
      cases hb : analyze m fuel q s with
      | none => simp [analyze,ha,hb] at h
      | some b =>
        obtain ⟨w,u⟩ := b
        simp [analyze,ha,hb] at h
        obtain ⟨rfl,rfl⟩ := h
        have cover : join (Layout k m v) (Layout k m w) ≤ Layout k m (v ||| w) :=
          fun j => by simp only [join,memo_at]; exact max_le (left_join ..) (right_join ..)
        first
        | exact enlarge (resultIf (p := .prog p) (q := .prog q) i true
            ⟨t,_,ip _ _ _ ha⟩ ⟨u,_,iq _ _ _ hb⟩) cover le_rfl
        | exact enlarge (resultIf (p := .prog p) (q := .prog q) i false
            ⟨t,_,ip _ _ _ ha⟩ ⟨u,_,iq _ _ _ hb⟩) cover le_rfl
  | loop i p ih =>
    cases hr : fixLoop (analyze m fuel p) fuel s with
    | none => simp [analyze,hr] at h
    | some pair =>
      obtain ⟨v,u⟩ := pair
      simp [analyze,hr] at h
      obtain ⟨rfl,rfl⟩ := h
      obtain ⟨initial,w,hb,stable⟩ := invariant fuel hr
      have fits : Layout k m w ≤ Layout k m v := fun j => (right_join m v w j).trans_eq (congrArg (fun s => grade m s j) stable)
      exact enlarge (resultLoop (body := .prog p) i (fun j => initial m j)
        ⟨u,_,ih _ _ _ hb⟩ fits) le_rfl (Nat.add_le_add_left (max_le_max_right _ (max_width ..)) _)

/-- Verify both the clock allowance and a common loop-carried layout. -/
def closed (m fuel s d : ℕ) (p : Prog k) : Bool :=
  match analyze m fuel p s with
  | none => false
  | some (o,v) => (o ||| s == s) && decide (v ≤ d)

theorem closed_bound {k m fuel s d} {p : Prog k} (ok : closed m fuel s d p = true) :
    Bound (.prog p) (fun i => grade m s i.val) (fun i => grade m s i.val) d := by
  cases h : analyze m fuel p s with
  | none => simp [closed,h] at ok
  | some pair =>
    obtain ⟨v,u⟩ := pair
    simp [closed,h] at ok
    exact enlarge (sound _ _ _ _ _ _ h) (fun i =>
      (left_join m v s i.val).trans_eq (congrArg (fun x => grade m x i.val) ok.1)) ok.2

/-- One input coefficient bounds every tape because the bank is finite. -/
theorem common_input {k} {l : ℕ → Fin k → ℕ} {g : StableDegree.State k}
    (h : ∀ i, PolyCost (fun n => l n i) (g i)) :
    ∃ C : ℕ, 1 ≤ C ∧ ∀ n i, l n i ≤ eval C n (g i) := by
  choose c hc using h
  exact ⟨supB c+1,Nat.succ_pos _,fun n i => (hc i n).trans
    (Nat.mul_le_mul_right _ ((le_supB _ i).trans (Nat.le_succ _)))⟩

/-- Check a phase that installs a more precise layout for its successor. -/
def between (m fuel s v d : ℕ) (p : Prog k) : Bool :=
  match analyze m fuel p s with
  | none => false
  | some (o,w) => (o ||| v == v) && decide (w ≤ d)

theorem between_bound {m fuel s v d} {p : Prog k} (ok : between m fuel s v d p = true) :
    Bound (.prog p) (fun i => grade m s i.val) (fun i => grade m v i.val) d := by
  cases h : analyze m fuel p s with
  | none => simp [between,h] at ok
  | some pair =>
    obtain ⟨out,w⟩ := pair
    simp [between,h] at ok
    exact enlarge (sound _ _ _ _ _ _ h) (fun i => (left_join m out v i.val).trans_eq
      (congrArg (fun z => grade m z i.val) ok.1)) ok.2

end SigabaNeo.Tape.Prog.PackedDegree
