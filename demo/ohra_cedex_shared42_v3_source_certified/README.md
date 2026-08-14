# OHRA → CEDex qualitative demos

![Overview](overview_10_demos.png)

Each image shows a source grasp that independently passes the same CEDex static test, the frozen OHRA decoder output, and the locked CEDex-refined Allegro grasp on the exact same object mesh.

| # | Object | Retarget | Source | Decoder | Target optimized | Image |
|---:|---|---|---:|---:|---:|---|
| 1 | Bottle (`obj_0000`) | Shadow Hand → Allegro | PASS (CEDex-refined) | FAIL | PASS | [PNG](demo_01_obj_0000.png) |
| 2 | Pillow (`obj_0013`) | Shadow Hand → Allegro | PASS (raw) | PASS | PASS | [PNG](demo_02_obj_0013.png) |
| 3 | ddg-gd_sweet_corn_poisson_000 (`obj_0022`) | Shadow Hand → Allegro | PASS (CEDex-refined) | PASS | PASS | [PNG](demo_03_obj_0022.png) |
| 4 | Bleach cleanser (`obj_0026`) | Shadow Hand → Allegro | PASS (CEDex-refined) | FAIL | PASS | [PNG](demo_04_obj_0026.png) |
| 5 | Magnifying glass (`obj_0028`) | Shadow Hand → Allegro | PASS (raw) | FAIL | PASS | [PNG](demo_05_obj_0028.png) |
| 6 | mujoco-Melissa_Doug_Jumbo_Knob_Puzzles_Bar (`obj_0029`) | Shadow Hand → Allegro | PASS (raw) | FAIL | PASS | [PNG](demo_06_obj_0029.png) |
| 7 | Bottle (`obj_0034`) | Shadow Hand → Allegro | PASS (raw) | PASS | PASS | [PNG](demo_07_obj_0034.png) |
| 8 | Bottle (`obj_0035`) | Shadow Hand → Allegro | PASS (CEDex-refined) | FAIL | PASS | [PNG](demo_08_obj_0035.png) |
| 9 | Candle (`obj_0036`) | Shadow Hand → Allegro | PASS (CEDex-refined) | FAIL | PASS | [PNG](demo_09_obj_0036.png) |
| 10 | Cell phone (`obj_0039`) | Shadow Hand → Allegro | PASS (raw) | PASS | PASS | [PNG](demo_10_obj_0039.png) |

These are qualitative selections only. The quantitative 42-object denominator and locked candidates are unchanged. The displayed source is always evaluated in the explicitly locked first evaluator slot.
