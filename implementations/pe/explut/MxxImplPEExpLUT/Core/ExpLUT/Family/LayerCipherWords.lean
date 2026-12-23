import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerCipherSplit
import SigabaNeoStd.Machines.Prog.Templates

namespace AdvancedEncryption.ExpLUT.LayerFamily.Address

open SigabaNeo SigabaNeo.Tape SigabaNeo.Tape.RingVM SigabaNeo.Lattices SigabaNeo.Lattices.Algo
  SigabaNeo.Encode AdvancedEncryption.ExpLUT.Prog AdvancedEncryption.PE.BranchingProgram Matrix
open AdvancedEncryption.PE.TapeBanks

/-- The initial constant registers for decoding a key and ciphertext of the indicated arity. -/
noncomputable def templates (D : Dims) (n : ℕ) (r : Fin 200) : List Bool :=
  match r.val with
  | 0 => []
  | 1 => [false]
  | 2 => List.replicate (D.N*D.K) false
  | 3 => true :: List.replicate (D.N * D.K - 1) false
  | 4 => List.replicate D.K false
  | 5 => List.replicate (D.K - 1) false
  | 6 => List.replicate (2 * D.K * (D.N * D.K)) false
  | 7 => List.replicate (4 * D.K * (D.N * D.K)) false
  | 8 => List.replicate (2 * D.K) false
  | 9 => List.replicate 2 false
  | 10 => List.replicate (2 * (2 * D.K) * D.K * (2 * D.K * (D.N * D.K))) false
  | 12 => List.replicate (2 ^ D.b) false
  | 15 => List.replicate (D.K - 2) false
  | 16 => List.replicate (dmBC D * (D.N * D.K)) false
  | 17 => List.replicate (dmBC D) false
  | 18 => List.replicate (dmJC D) false
  | 19 => List.replicate (dmJC D * (D.N * D.K)) false
  | 20 => List.replicate (EncW.gD D) false
  | 56 => List.replicate (D.K * (D.N * D.K)) false
  | 74 => List.replicate (dmJ D) false
  | 75 => [true]
  | 180 => List.replicate (dm2 * (dmBC D * (D.N * D.K))) false
  | 181 => List.replicate (dmJ D * (dm2 * (dmCol D * (D.N * D.K)))) false
  | 182 => List.replicate (dmPos n * (dmCol D * (D.N * D.K))) false
  | 183 => List.replicate (dmPos n * (dmDig D * (dm2 * (dmCol D * (D.N * D.K))))) false
  | 184 => List.replicate (dmB D * (dmDig D * (dm2 * (dmCol D * (D.N * D.K))))) false
  | 185 => List.replicate (dm2 * (D.N * D.K)) false
  | 186 => List.replicate (dmB D * (dmDig D * (dmCol D * (D.N * D.K)))) false
  | 187 => List.replicate (dmPos n * (dmDig D * (dmCol D * (D.N * D.K)))) false
  | 188 => List.replicate (4 * D.K) false
  | 189 => List.replicate (famMLen D) false
  | _ => []

def retained : List (Fin 247) := [tWd 73,tWd 76,tWd 77]
def initialized := (List.finRange 247).filter (fun k => !(retained.contains k))

private noncomputable def words (D : Dims) (n : ℕ) (C sk ct : List Bool) : St :=
  Function.update (Function.update (Function.update (templates D n) 73 C) 76 sk) 77 ct

theorem initialize_run (D : Dims) (n : ℕ) (s : Store 247) :
    (setTapes (enc D.N D.K (templates D n)) initialized).run s =
      enc D.N D.K (words D n (s (tWd 73)) (s (tWd 76)) (s (tWd 77))) := by
  rw [setTapes_run]
  simp only [words,enc,← update_tWd]
  funext k
  by_cases h1 : k = tWd 73 <;> by_cases h2 : k = tWd 76 <;> by_cases h3 : k = tWd 77 <;>
    first | (subst k; simp [initialized,retained,Function.update_apply,tWd]) |
      simp [initialized,retained,Function.update_apply,h1,h2,h3]

private theorem initial_layout (D : Dims) {n : ℕ}
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin n)) (k : Keyt D)
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin n)) (C : List Bool) :
    DInit D (mpk,k) C ct (words D n C ((mpkEncAt D n).enc mpk ++ (keyEnc D).enc k)
      ((ctEncAt D n).enc ct)) := by
  constructor
  · constructor <;> rfl
  all_goals first | rfl | exact List.length_replicate

noncomputable def decryptWords (D : Dims) (bits t : ℕ) : Tape.Prog 352 :=
  .seq (first 105 (.seq (setTapes (enc D.N D.K (templates D (t+1))) initialized)
    (compile splitFields).flat)) (decryptFields D bits t)

theorem decryptWords_run (D : Dims) {S t : ℕ} (hS : 0 < S) (F : Growing.Program S (t+1))
    (hb : D.b = address S) (hK : D.b ≤ D.K)
    (mpk : MPK (setting D) (Wb D) (Jh D) (Fin (t+1))) (k : Keyt D)
    (ct : Ciphertext (setting D) (Wb D) (Jh D) (Fin (t+1))) (s : Store 247) (q : Store 105)
    (p : s (tWd 73) = matrixTableWord hS F)
    (key : s (tWd 76) = (mpkEncAt D (t+1)).enc mpk ++ (keyEnc D).enc k)
    (cipher : s (tWd 77) = (ctEncAt D (t+1)).enc ct) :
    (decryptWords D (address S) t).run (banks s q) (Fin.castAdd 105 (tWd 179)) =
      [Prog.decodeBit D (decryptRaw (helperMap D) mpk (GrowingBP.program hS F) k ct)] := by
  have ready := splitFields_ready hS F mpk k ct _ (initial_layout D mpk k ct _)
  rw [decryptWords,Tape.Prog.run_seq,first_run,Tape.Prog.run_seq,initialize_run,
    run_flat_compile D.N_pos D.K_pos,p,key,cipher]
  exact decryptFields_run hS F mpk k ct hb hK _ q ready.fields ready.start ready.layout

end AdvancedEncryption.ExpLUT.LayerFamily.Address
