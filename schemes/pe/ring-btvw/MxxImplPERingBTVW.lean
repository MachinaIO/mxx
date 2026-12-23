import MxxImplPERingBTVW.LayerImplementation
import MxxImplPERingBTVW.AHAssembly
import MxxImplPERingBTVW.Registry
import MxxImplPERingBTVW.LayerRowState
import MxxImplPERingBTVW.ReductionCompsBound
import MxxImplPERingBTVW.Params.Stat
import MxxImplPERingBTVW.Prog.Blocks
import MxxImplPERingBTVW.Prog.Chi
import MxxImplPERingBTVW.Prog.CostConf
import MxxImplPERingBTVW.Prog.Lift
import MxxImplPERingBTVW.Prog.Post
import MxxImplPERingBTVW.Prog.Setup5
import MxxImplPERingBTVW.Prog.SetupEncDescA
import MxxImplPERingBTVW.Prog.SetupLaws
import MxxImplPERingBTVW.Prog.SetupTime
import MxxImplPERingBTVW.Prog.SetupTime3
import MxxImplPERingBTVW.Prog.UBLoop

/-!
# RingBTVW Predicate Encryption Implementation (`schemes/pe/ring-btvw/`)

Standalone sibling PE package to `schemes/pe/explut/`, providing the RingBTVW
branching-program PE construction (`LayerImplementation`, `AHAssembly`, `Registry`) and
reusable tape-program/sampler/reduction modules shared by `MxxImplPEExpLUT`.
-/
