import SigabaNeoStd.Lattices.ProgAlgo.FhatGenTape
import MxxImplPEExpLUT.Core.RingBTVW.LayerGateMachine
import SigabaNeoStd.Lattices.ProgAlgo.KeySumT
import SigabaNeoStd.Machines.Prog.Templates

namespace AdvancedEncryption.RingBTVW.LayerProgram

open SigabaNeo SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo SigabaNeo.Tape
open SigabaNeo.Tape.ValVM Matrix Fresh PE.BranchingProgram

private abbrev slots (N k : ℕ) := (Enum.list (α := BI N k)).length

private def position (N k c i j : ℕ) :=
  if h : c < 2*k ∧ i < k ∧ j < N then
    biIx ((0,colE k ⟨c,h.1⟩,⟨i,h.2.1⟩,⟨j,h.2.2⟩) : BI N k)
  else 0

def fieldStore (N K stride offset : ℕ) (rows : List Bool) : Store 86 := fun i =>
  let k := K+1
  let v := publicRowBits N K
  match i.val with
  | 1 => rows
  | 2 => Tape.Prog.posW (slots N k) N k (position N k)
  | j => List.replicate (match j with
    | 3 => K | 4 => N | 5 => N*K | 6 => k | 7 | 8 => 2*k
    | 9 | 14 => 2*k*N | 10 | 13 => v | 16 => stride | 17 => offset | 11 => 2*k*v
    | 12 => 1 | 15 => slots N k | _ => 0) false

theorem field_positions_length (N K stride offset : ℕ) :
    (fieldStore N K stride offset [] 2).length =
      2*(K+1)*((K+1)*(N*(Enum.list (α := BI N (K+1))).length)) := by
  apply FhatGen.length_posW
  intro c i j hc hi hj
  simp only [position,hc,hi,hj,and_self,dite_true]
  exact (biIx_lt _).le

private abbrev sumStore (N K : ℕ) := fieldStore N K (publicRowBits N K) 0

private theorem fieldStore_templates (N K stride offset : ℕ) (rows : List Bool) :
    Tape.Prog.KTmpl N K (K+1) 1 (slots N (K+1)) stride offset (fieldStore N K stride offset rows) := by
  constructor <;> simp [fieldStore,publicRowBits]

private theorem fieldStore_scratch (N K stride offset : ℕ) (rows : List Bool) (i : Fin 86) (hi : 18 ≤ i.val) :
    fieldStore N K stride offset rows i = [] := by
  obtain ⟨j,hj⟩ := Nat.exists_eq_add_of_le hi
  simp only [fieldStore,hj,Nat.add_comm 18 j]
  rfl

/-- Sum the selected matrix field from fixed-width output records. -/
theorem sumField {N K stride offset : ℕ} (hk : 2^K < 2^(K+1))
    (mat : BI N (K+1) → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K))
    (A : BI N (K+1) → List Bool) (len : ∀ b, (A b).length = stride)
    (fits : offset + publicRowBits N K ≤ stride)
    (field : ∀ b, ((A b).drop offset).take (publicRowBits N K) = rowW N K (K+1) (mat b)) :
    Tape.Prog.keySumP.run (fieldStore N K stride offset (bw A)) 0 = rowW N K (K+1)
      (∑ b : Fin 1 × Fresh.Col (K+1) × Fin (K+1) × Fin N, mat (0,b.2) * (topBin N K (K+1) hk.le).ginv
        ((coeffBits N (2^K) (K+1) hk.le (Fin 1) (Fresh.Col (K+1))).V b)) := by
  have hl : ∀ w ∈ (Enum.list (α := BI N (K+1))).map A, w.length = stride := by
    intro w hw; obtain ⟨b,_,rfl⟩ := List.mem_map.mp hw; exact len b
  rw [Tape.Prog.run_keySumP _ (fieldStore_templates ..) (fieldStore_scratch N K stride offset (bw A)) (position N (K+1))
    (fun c hc i hi j hj => by simp only [position,hc,hi,hj,and_self,dite_true]; exact (biIx_lt _).le) rfl,
    Function.update_self,← Tape.Prog.keySumW_eq_keySumMW]
  apply keySumW_enc hk.le
  intro c i j
  let b : BI N (K+1) := (0,colE _ c,i,j)
  have pos : position N (K+1) c i j = biIx b := by simp [position,c.isLt,i.isLt,j.isLt,b]
  have hidx : biIx b < ((Enum.list (α := BI N (K+1))).map A).length := by simpa using biIx_lt b
  simp only [one_mul]
  change Tape.Prog.readW stride offset (publicRowBits N K) ((Enum.list.map A).flatten) (_) = rowW N K (K+1) (mat b)
  rw [pos,Tape.Prog.readW_flatten _ hl hidx fits,List.getElem_map,getElem_biIx]
  exact field b

/-- Shared projection sum for key generation and ciphertext evaluation. -/
theorem sumRows {N K : ℕ} (hk : 2^K < 2^(K+1))
    (mat : BI N (K+1) → Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) :
    let rows := bw (fun b => rowW N K (K+1) (mat b))
    (Tape.Prog.keySumP.run (sumStore N K rows)) 0 = rowW N K (K+1)
      (∑ b : Fin 1 × Fresh.Col (K+1) × Fin (K+1) × Fin N, mat (0,b.2) * (topBin N K (K+1) hk.le).ginv
        ((coeffBits N (2^K) (K+1) hk.le (Fin 1) (Fresh.Col (K+1))).V b)) := by
  apply sumField hk mat (fun b => rowW N K (K+1) (mat b))
    (fun b => by simp [rowW,length_matW,publicRowBits]) (by simp)
  intro b
  simp [rowW,length_matW,publicRowBits,List.take_of_length_le]


/-- Sum the contiguous output bundle of the register evaluator using the compiled matrix loops. -/
theorem sumRows_keyMatrix {n N K : ℕ} (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) n hk) (Fin c.d) (TrapCol (K+1)))
    (f : (paramsAt (N := N) n hk).Pred) :
    let P := fhatSLP (N := N) hk f.1 f.2
    let rows := bw (fun b => rowW N K (K+1) (slpPK (topBin N K (K+1) hk.le) pk.Bj P.1 (P.2 b)))
    (Tape.Prog.keySumP.run (sumStore N K rows)) 0 = rowW N K (K+1) (RingBTVW.keyMatrix pk f) := by
  exact sumRows hk _

def fieldTapes := (List.finRange 86).filter (· != 1)

/-- Initialize the matrix summation templates for fixed-width records on tape one. -/
def fieldBlock (N K stride offset : ℕ) : Tape.Prog 86 :=
  .seq (setTapes (fieldStore N K stride offset []) fieldTapes) Tape.Prog.keySumP

theorem fieldBlock_run (N K stride offset : ℕ) (s : Store 86) :
    (fieldBlock N K stride offset).run s = Tape.Prog.keySumP.run (fieldStore N K stride offset (s 1)) := by
  rw [fieldBlock,Tape.Prog.run_seq,setTapes_run]
  congr 1
  funext i
  by_cases h : i = 1
  · subst i; simp [fieldTapes,fieldStore]
  · have mem : i ∈ fieldTapes := by simp [fieldTapes,h]
    simp only [mem,ite_true]
    unfold fieldStore
    have hi : i.val ≠ 1 := fun e => h (Fin.ext e)
    split <;> simp_all

private abbrev sumBlock (N K : ℕ) := fieldBlock N K (publicRowBits N K) 0

/-- Connect the projection input to the evaluator output and keep tape zero for the sum. -/
def projectionPorts : Fin 86 ↪ Fin 256 :=
  (Fin.castLEEmb (by decide : 86 ≤ 256)).trans (Equiv.swap (1 : Fin 256) (tWd OUTW)).toEmbedding

/-- The sum block reads the evaluator output directly through its tape embedding. -/
noncomputable def matrixProgram (S n N K : ℕ) (hk : 2^K < 2^(K+1)) (d : ℕ) : XProg 256 :=
  .seq (evaluateRows S n N K hk d) (.frame projectionPorts (.prog (sumBlock N K)))

theorem matrixProgram_wf (S n N K : ℕ) (hk : 2^K < 2^(K+1)) (d : ℕ) :
    (matrixProgram S n N K hk d).WF :=
  ⟨evaluateRows_wf ..,setTapes_wf ..,Tape.Prog.wf_keySumP⟩

theorem matrixProgram_law {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (hN : 0 < N) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (e : Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (r : Rq N K) :
    ((matrixProgram S (t+1) N K hk c.d).law (evaluatorInput
      ((masterCodec (t+1) hk c).enc (pk,e,r)) exec.word)).map (fun s => s 0) =
      PMF.pure (rowW N K (K+1) (RingBTVW.keyMatrix pk exec.predicate)) := by
  let get := fun rows => Tape.Prog.keySumP.run (sumStore N K rows) 0
  have step (s : Store 256) : ((XProg.frame projectionPorts (.prog (sumBlock N K))).law s).map
      (fun u => u 0) = PMF.pure (get (s (tWd OUTW))) := by
    rw [XProg.law_frame,XProg.law_prog,Tape.Prog.law_eq_run_of_coinFree _
      (show (sumBlock N K).CoinFree from by
        simp only [sumBlock,fieldBlock,Tape.Prog.CoinFree,Tape.Prog.coinFreeB,Bool.and_eq_true]
        exact ⟨setTapes_det ..,by rfl⟩),PMF.pure_map,PMF.pure_map,
      fieldBlock_run]
    change PMF.pure (embedF projectionPorts s _ (projectionPorts 0)) = _
    rw [embedF_apply_self]
    rfl
  rw [matrixProgram,XProg.law_seq,PMF.map_bind]
  simp only [step]
  have rows := congrArg (PMF.map get) (evaluateRows_law exec hN hk c pk e r)
  rw [PMF.map_comp,PMF.pure_map] at rows
  rw [← sumRows_keyMatrix hk c pk exec.predicate]
  exact rows

/-- The compiled key-matrix stage for a serialized master key and internal register stream. -/
noncomputable def matrixMachine {N K : ℕ} (S n : ℕ) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1)) : Machine :=
  framedRegisterMachine S n hk c (matrixProgram S n N K hk c.d) 0

theorem matrixMachine_law {S t N K : ℕ} (exec : RegisterExecution S (t+1))
    (hN : 0 < N) (hk : 2^K < 2^(K+1)) (c : Conf N K (K+1))
    (pk : MPK (paramsAt (N := N) (t+1) hk) (Fin c.d) (TrapCol (K+1)))
    (e : Matrix (Fin 1) (Fresh.Col (K+1)) (Rq N K)) (r : Rq N K) :
    (matrixMachine S (t+1) hk c).run
      (encodeTuple [(masterCodec (t+1) hk c |>.enc (pk,e,r)),exec.word]) =
      PMF.pure (rowW N K (K+1) (RingBTVW.keyMatrix pk exec.predicate)) := by
  rw [matrixMachine,framedRegisterMachine_law exec hk c _ _ (matrixProgram_wf ..)]
  exact matrixProgram_law exec hN hk c pk e r

end AdvancedEncryption.RingBTVW.LayerProgram
