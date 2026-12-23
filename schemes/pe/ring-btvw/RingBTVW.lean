import RingBTVW.LayerImplementation
import RingBTVW.AHAssembly
import RingBTVW.Registry
import RingBTVW.LayerRowState
import RingBTVW.ReductionCompsBound
import RingBTVW.Params.Stat
import RingBTVW.Prog.Blocks
import RingBTVW.Prog.Chi
import RingBTVW.Prog.CostConf
import RingBTVW.Prog.Lift
import RingBTVW.Prog.Post
import RingBTVW.Prog.Setup5
import RingBTVW.Prog.SetupEncDescA
import RingBTVW.Prog.SetupLaws
import RingBTVW.Prog.SetupTime
import RingBTVW.Prog.SetupTime3
import RingBTVW.Prog.UBLoop

/-!
# RingBTVW Predicate Encryption Implementation (`schemes/pe/ring-btvw/`)

Standalone sibling PE package to `schemes/pe/explut/`, providing the RingBTVW
branching-program PE construction (`LayerImplementation`, `AHAssembly`, `Registry`) and
reusable tape-program/sampler/reduction modules shared by `ExpLUT`.
-/
