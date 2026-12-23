import MxxImplPEExpLUT.Core.RingBTVW.LayerGateCost

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Encode
open SigabaNeo.Tape SigabaNeo.Tape.ValVM PE.BranchingProgram

abbrev publicRowBits (N K : ℕ) := 2*(K+1)*(N*K)

def bundleBits (N K : ℕ) := (Enum.list (α := BI N (K+1))).length * publicRowBits N K

theorem bundleBits_eq (N K : ℕ) : bundleBits N K = 8*(K+1)^3*N^2*K := by
  simp only [bundleBits, publicRowBits, BI, Enum.length_prod, RingBTVW.Algo.len_fin]
  ring

def gateStore (N K : ℕ) : Store 132 := fun i => List.replicate
  (match i.val with
   | 3 => K | 4 => N | 5 => N*K | 6 => K+1 | 7 => 2*(K+1) | 8 => 1
   | 9 => 2*(K+1)*N | 10 => publicRowBits N K | 11 => 2*(K+1)*publicRowBits N K
   | _ => 0) false

private theorem gateStore_pre (N K : ℕ) : publicGatePre N K (K+1) (gateStore N K) := by
  constructor
  · rintro ⟨_ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | _ | j,hj⟩ h <;>
      first | rfl | (simp only at h; omega)
  · repeat' constructor
    all_goals exact List.length_replicate ..

private abbrev rows {n N K : ℕ}
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fin 2 × Fin (K+1)) (Rq N K)) :=
  fun i b => rowW N K (K+1) (Bj (i,b))

private abbrev gadget (N K : ℕ) := gadW N K (K+1)
private abbrev nand (N K : ℕ) := nandPKW N K (K+1)
abbrev constBundle (N K : ℕ) := cstW (publicRowBits N K) (nand N K) N K (gadget N K)

def publicBundles {n N K : ℕ} (S : ℕ)
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fin 2 × Fin (K+1)) (Rq N K)) :=
  constBundle N K :: (List.finRange (n*8)).map (fun i => bw (rows Bj i)) ++
    List.replicate (operandWidth S n - n*8) (constBundle N K)

private theorem lengths {n N K : ℕ} (S : ℕ)
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fin 2 × Fin (K+1)) (Rq N K)) :
    UV (bundleBits N K) (publicBundles S Bj) := by
  have one := length_gadW N K (K+1)
  have zero : (fV (publicRowBits N K) (nand N K) (gadget N K) (gadget N K)).length =
      publicRowBits N K := by
    apply (publicGate_step N K (K+1)).len <;> simp
  have hc : (constBundle N K).length = bundleBits N K := length_bw (constRepVV_len _ _ one zero _)
  intro x hx
  simp only [publicBundles,List.cons_append,List.mem_cons,List.mem_append] at hx
  rcases hx with rfl | hx | hx
  · exact hc
  · obtain ⟨i,_,rfl⟩ := List.mem_map.mp hx
    exact length_bw (fun b => by simp [rows,rowW,length_matW,publicRowBits])
  · rwa [List.eq_of_mem_replicate hx]

private theorem bundle_count {n N K : ℕ} (S : ℕ)
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fin 2 × Fin (K+1)) (Rq N K)) :
    (publicBundles S Bj).length = operandWidth S n+1 := by simp [publicBundles,operandWidth]; omega

/-- Bit length of the initialized register store, including all padded wire slots. -/
theorem publicStore_length {S n N K : ℕ}
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fin 2 × Fin (K+1)) (Rq N K)) :
    (publicBundles S Bj).flatten.length = (operandWidth S n+1)*(8*(K+1)^3*N^2*K) := by
  rw [ValVM.length_flatten_of (lengths S Bj),bundle_count,bundleBits_eq]

/-- The store initialized for the positive public circuit has tight degree 17 at fixed S.
Its length is independent of the values of the public matrix rows. -/
theorem publicStore_tight (S : ℕ) (hS : 0 < S)
    (Bj : (n : ℕ) → let m := parameterIndex S n
      Input n × BI (Family.degree m) (Family.digits m) →
        Matrix (Fin 1) (Fin 2 × Fin (Family.digits m)) (Rq (Family.degree m) (Family.modulusBits m))) :
    TightCost (fun n => (publicBundles S (Bj n)).flatten.length) (.polynomial 17 (by decide)) := by
  let m := parameterIndex S
  have width : PolyCost (fun n => operandWidth S n+1) 1 := by
    change PolyCost (fun n : ℕ => n*8+1+(3+n*(S*1020))+1) 1
    exact ((((PolyCost.index.mul (PolyCost.const 8)).add (PolyCost.const 1)).add
      ((PolyCost.const 3).add (PolyCost.index.mul (PolyCost.const (S*1020))))).add (PolyCost.const 1))
  have upper := width.mul ((((PolyCost.const 8).mul ((digits_upper S).pow 3)).mul
    ((ring_upper S).pow 2)).mul (width_upper S))
  have eq : (fun n => (publicBundles S (Bj n)).flatten.length) =
      (fun n => (operandWidth S n+1)*(8*(Family.digits (m n))^3*(Family.degree (m n))^2*Family.modulusBits (m n))) :=
    funext fun n => publicStore_length (Bj n)
  rw [eq]
  apply TightCost.of_polynomial _ (upper.costLe (by decide)) 1
  apply Filter.Eventually.of_forall
  intro n
  have hs := scale_ge_layers S n hS
  have hK : n^2 ≤ Family.modulusBits (m n) := (Nat.pow_le_pow_left hs 2).trans
    ((Nat.le_mul_of_pos_left _ (Nat.two_pow_pos 27)).trans_eq (Family.modulusBits_eq _).symm)
  have hk : n^2 ≤ Family.modulusBits (m n)+1 := hK.trans (Nat.le_succ _)
  have hN : n^4 ≤ Family.degree (m n) := (Nat.pow_le_pow_left hs 4).trans
    ((Nat.le_mul_of_pos_left _ (Nat.two_pow_pos 36)).trans_eq (Family.degree_eq _).symm)
  have hw : n ≤ operandWidth S n+1 := by unfold operandWidth; omega
  have lb : n^17 ≤ (operandWidth S n+1)*(8*(Family.modulusBits (m n)+1)^3*(Family.degree (m n))^2*Family.modulusBits (m n)) := by
    calc n^17 = n*(1*(n^2)^3*(n^4)^2*n^2) := by ring
         _ ≤ _ := by gcongr; decide
  rw [one_mul]
  convert (show (n:ℝ)^17 ≤ ((_ : ℕ):ℝ) from by exact_mod_cast lb) using 1 <;> norm_num [Family.digits,m]

/-- Input word registers of the public NAND interpreter. The counter and stream are
derived from the very register program whose homomorphic evaluation is requested. -/
def wireTemplates (S n N K count V slot : ℕ) (one zero : List Bool) : St := fun j =>
  let k := K+1
  let width := operandWidth S n
  let fill := fun count => List.replicate count false
  match j.val with
  | 10 => one | 11 => zero | 12 => fill k | 13 => fill (K+2)
  | 14 => fill (k*V) | 15 => fill ((K+2)*V) | 16 => fill ((K+3)*V)
  | 20 => fill K | 27 => fill 2 | 29 => fill 1 | 41 => [true] | 42 => [false]
  | 44 => fill (treeHeight N k) | 53 => fill (N*V) | 54 => fill (N*(k*V))
  | 56 => fill (2*k) | 58 => fill ((2*k*N+1)*(k*V)) | 59 => fill (2*k*N+1)
  | 90 => [true,true] | 91 => List.replicate k true | 92 => fill N | 93 => fill (N-1)
  | 94 => fill ((N-1)*V) | 95 => fill (K*V) | 97 => fill (2*(N*(k*V)))
  | 98 => fill (2*k*(N*(k*V))) | 99 => (List.replicate k zero).flatten
  | 102 => fill count | 110 => fill slot | 111 => fill ((width+1)*slot)
  | 112 => fill (2*((width+1)*slot)) | 113 => fill width | _ => []

private def staticWords (S n N K count : ℕ) : St :=
  let V := publicRowBits N K
  let one := gadget N K
  wireTemplates S n N K count V (bundleBits N K) one (fV V (nand N K) one one)

def registerWords (S n N K count : ℕ) (dataWord stream : List Bool) : St :=
  Function.update (Function.update (staticWords S n N K count) GST dataWord) GS stream

/-- Every register except the data store and the stream holds its wire template. -/
theorem registerWords_static {S n N K count : ℕ} {dataWord stream : List Bool} {j : Fin 120}
    (data : j ≠ GST) (word : j ≠ GS) : ∃ one zero : List Bool,
    registerWords S n N K count dataWord stream j =
      wireTemplates S n N K count (publicRowBits N K) (bundleBits N K) one zero j :=
  ⟨_,_,by simp only [registerWords, staticWords, Function.update_of_ne data, Function.update_of_ne word]; rfl⟩

theorem registerWords_update (S n N K count : ℕ) (dataWord stream : List Bool) :
    Function.update (Function.update (registerWords S n N K count [] []) GST dataWord) GS stream =
      registerWords S n N K count dataWord stream := by
  funext j
  by_cases g : j = GS <;> by_cases d : j = GST <;> simp_all [registerWords, Function.update_apply]

def publicWordStore {S n N K : ℕ} (exec : RegisterExecution S n)
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fin 2 × Fin (K+1)) (Rq N K)) : St :=
  registerWords S n N K exec.code.length (publicBundles S Bj).flatten exec.word.tail

/-- Run the executable register evaluator on the public rows of the key. -/
theorem initialized_public_rows {S n N K : ℕ} (exec : RegisterExecution S n)
    (hN : 0 < N) (hk : 2^K < 2^(K+1))
    (Bj : Input n × BI N (K+1) → Matrix (Fin 1) (Fin 2 × Fin (K+1)) (Rq N K)) :
    let P := fhatSLP (N := N) hk exec.predicate.1 exec.predicate.2
    Prog.run (XProg.flat (compileA publicGateCert (rloopC nandC)).toX)
      (ValVM.enc (gateStore N K) (publicRowBits N K) (publicWordStore exec Bj)) (tWd OUTW) =
      bw (fun b => rowW N K (K+1) (slpPK (topBin N K (K+1) hk.le) Bj P.1 (P.2 b))) := by
  apply Eq.trans _ (public_bundle_rows exec hk Bj)
  have row : ∀ i b, (rows Bj i b).length = publicRowBits N K := fun _ _ => by
    simp [rows, rowW, length_matW, publicRowBits]
  have one := length_gadW N K (K+1)
  have zero : (fV (publicRowBits N K) (nand N K) (gadget N K) (gadget N K)).length =
      publicRowBits N K := by apply (publicGate_step N K (K+1)).len <;> simp
  have empty (i : Fin 132) (h : i.val < 3) : gateStore N K i = [] := by
    rcases i with ⟨_ | _ | _ | j,hj⟩ <;> first | rfl | (simp only at h; omega)
  apply run_public_evaluator exec _ (gateStore_pre N K) empty hN _ one _ row
  · refine ⟨length_bw (constRepVV_len _ _ one zero _), lengths S Bj, bundle_count S Bj,
      bnd_rpSP exec.fits _, ?_, ?_, ?_, ?_⟩
    all_goals exact List.length_replicate ..
  · constructor
    · constructor <;> first | exact one | exact zero | exact List.length_replicate ..
    all_goals first | rfl | exact List.length_replicate ..
  · rfl
  · rfl
  · exact List.length_replicate ..

end AdvancedEncryption.RingBTVW.LayerProgram
