# PlyAttention — Experimental results

Snapshot: 2026-12-12 (Cairo). Source branch: `experiment`; source commit: `ead9fd841dfb1e34dd7ed6fc66ac75aaf297b1bd`.

Reverse chronological order uses the original workflow sequence where known; the historical repository is not accessible, so original execution timestamps are not asserted. The branch imported the preliminary and matched scratch evidence on 2026-12-07. All four tracked numeric result files are reproduced below; other original reports are indexed in the external release, not independently opened here. No new experiments or pooled claims.

## 2026-12-07 — final matched scratch evidence (historical run 47809102412)

50,000 training / 5,000 validation / 5,000 test positions; exact history, game-disjoint ALLIE split, 1600 Elo. Engine target Stockfish 17.1 8,000 nodes; test reference 32,000 nodes. Four architectures × two targets × three seeds = 24 fresh runs. Selected checkpoint minimizes validation NLL; 8,000-step endpoint is a separate comparison. CAH is the historical identifier of PlyAttention. Accuracy is a fraction.

### Mean test results across the three seeds (derived from tracked CSV)

| Target | Architecture | Selected NLL | Selected accuracy | 8k NLL | Final NLL |
| --- | --- | --- | --- | --- | --- |
| engine | BASE | 2.589376652 | 0.274333333 | 2.685587580 | 3.024630129 |
| engine | LOCAL-FFN | 2.643360489 | 0.260933333 | 2.787597682 | 2.923079585 |
| engine | GLOBAL | 2.634813062 | 0.261866667 | 2.789955521 | 2.913277966 |
| engine | CAH | 2.638660038 | 0.262733333 | 2.764172743 | 3.021183778 |
| human | BASE | 2.421146735 | 0.315600000 | 2.540086057 | 2.872760483 |
| human | LOCAL-FFN | 2.548166017 | 0.299133333 | 2.694982187 | 3.082831041 |
| human | GLOBAL | 2.510301528 | 0.303000000 | 2.702770182 | 2.935115794 |
| human | CAH | 2.521967540 | 0.303666667 | 2.727635749 | 2.907494420 |

BASE has lower mean selected NLL than CAH in both arms. Representation differences do not establish predictive superiority.

### All 24 test records

Source: [experiments/results/paired_scratch_test.csv](experiments/results/paired_scratch_test.csv).

| arm | architecture | seed | selected_step | stop_step | selected_nll | selected_accuracy | common8000_nll | final_nll |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engine | BASE | 42 | 6000 | 12000 | 2.6271728699 | 0.2716 | 2.6861440626 | 3.0628371771 |
| engine | BASE | 123 | 4000 | 10000 | 2.6211782896 | 0.2622 | 2.666215733 | 2.8349284242 |
| engine | BASE | 456 | 6000 | 12000 | 2.5197787968 | 0.2892 | 2.7044029452 | 3.1761247859 |
| engine | LOCAL-FFN | 42 | 4000 | 10000 | 2.6642490539 | 0.2716 | 2.8442376618 | 3.0323600801 |
| engine | LOCAL-FFN | 123 | 4000 | 10000 | 2.636094075 | 0.2542 | 2.7869292107 | 2.9330053849 |
| engine | LOCAL-FFN | 456 | 4000 | 10000 | 2.6297383373 | 0.257 | 2.7316261742 | 2.8038732893 |
| engine | GLOBAL | 42 | 4000 | 10000 | 2.6517305469 | 0.2658 | 2.8453210393 | 2.9996977667 |
| engine | GLOBAL | 123 | 4000 | 10000 | 2.6157627546 | 0.2614 | 2.7726215036 | 2.8929508739 |
| engine | GLOBAL | 456 | 4000 | 10000 | 2.6369458852 | 0.2584 | 2.7519240205 | 2.8471852586 |
| engine | CAH | 42 | 2000 | 8000 | 2.6752000532 | 0.2596 | 2.7883030341 | 2.7883030341 |
| engine | CAH | 123 | 4000 | 10000 | 2.6129525858 | 0.263 | 2.7222012143 | 2.9742610156 |
| engine | CAH | 456 | 6000 | 12000 | 2.6278274754 | 0.2656 | 2.7820139811 | 3.3009872854 |
| human | BASE | 42 | 4000 | 10000 | 2.4118922826 | 0.3168 | 2.5609111049 | 2.9265704793 |
| human | BASE | 123 | 4000 | 10000 | 2.4263414053 | 0.3144 | 2.4833761364 | 2.8471855329 |
| human | BASE | 456 | 4000 | 10000 | 2.4252065179 | 0.3156 | 2.5759709296 | 2.8445254355 |
| human | LOCAL-FFN | 42 | 6000 | 12000 | 2.5839610694 | 0.3004 | 2.7203664158 | 3.1771076576 |
| human | LOCAL-FFN | 123 | 6000 | 12000 | 2.5344746683 | 0.2992 | 2.6712085195 | 3.210935924 |
| human | LOCAL-FFN | 456 | 4000 | 10000 | 2.5260623146 | 0.2978 | 2.693371625 | 2.8604495413 |
| human | GLOBAL | 42 | 4000 | 10000 | 2.4950311653 | 0.305 | 2.7833708733 | 3.0113847642 |
| human | GLOBAL | 123 | 4000 | 10000 | 2.5358428107 | 0.299 | 2.6200981462 | 2.7894355795 |
| human | GLOBAL | 456 | 4000 | 10000 | 2.5000306089 | 0.305 | 2.704841527 | 3.004527037 |
| human | CAH | 42 | 4000 | 10000 | 2.5175509058 | 0.3012 | 2.7924634383 | 2.9582248048 |
| human | CAH | 123 | 4000 | 10000 | 2.5156889076 | 0.3036 | 2.6307273358 | 2.8518512724 |
| human | CAH | 456 | 4000 | 10000 | 2.5326628071 | 0.3062 | 2.7597164738 | 2.9124071822 |

### All matched representation records (initialization and common 8k)

Source: [experiments/results/paired_scratch_mechanisms.csv](experiments/results/paired_scratch_mechanisms.csv). Rank is final-action effective rank; CKA compares CAH to GLOBAL; intervention deltas are CAH validation NLL changes. Diagnostic set: 1,000 validation positions. Positive endpoint intervention deltas occur in all six seed/target pairs; upstream board CKA is 1 at initialization and below 1 at 8k. This is descriptive evidence, not proof of universal improvement.

| arm | seed | step | final_action_rank | global_final_action_rank | cka_final_action | cka_board | cka_context | shared_delta_nll | cyclic_delta_nll |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engine | 42 | 0 | 31.958259074 | 31.9581719641 | 0.9999976327 | 1.0 | 0.9981910747 | 0.0002099571 | 0.0001827699 |
| engine | 42 | 8000 | 12.314221434 | 6.8494951408 | 0.3719482569 | 0.4603420795 | 0.0172463823 | 0.1513428138 | 0.185867705 |
| engine | 123 | 0 | 31.3646310956 | 31.3702609633 | 0.9999974806 | 1.0 | 0.9991661677 | -0.0003016524 | -0.0001158167 |
| engine | 123 | 8000 | 11.657306795 | 8.2821788584 | 0.5971205253 | 0.6468729612 | 0.2211568208 | 0.0539013578 | 0.05176825 |
| engine | 456 | 0 | 33.0597606244 | 33.0604073241 | 0.9999968151 | 1.0 | 0.9990323997 | 3.12381e-05 | -3.90089e-05 |
| engine | 456 | 8000 | 13.1778386748 | 8.1760327344 | 0.5729120731 | 0.6205175271 | 0.108563041 | 0.180449384 | 0.2488512546 |
| human | 42 | 0 | 31.9582592723 | 31.9581717956 | 0.9999976327 | 1.0 | 0.9981910776 | 0.00016012 | 0.000168775 |
| human | 42 | 8000 | 13.420951515 | 9.6690883678 | 0.4912727704 | 0.6144899602 | 0.1361290894 | 0.2605902388 | 0.3075982943 |
| human | 123 | 0 | 31.3646310362 | 31.3702608139 | 0.9999974806 | 1.0 | 0.9991661675 | -0.0002454973 | -0.0001131386 |
| human | 123 | 8000 | 13.352620341 | 6.9945995357 | 0.4541903009 | 0.5371035757 | 0.0347523511 | 0.0621273553 | 0.0704123114 |
| human | 456 | 0 | 33.0597616659 | 33.0604083302 | 0.9999968151 | 1.0 | 0.9990323997 | 9.31679e-05 | -1.16869e-05 |
| human | 456 | 8000 | 14.3476253855 | 10.2161207609 | 0.4362588834 | 0.5871942362 | 0.1593563672 | 0.1227410452 | 0.1381155785 |

### Additional original evidence (external to branch)

The release contains 68 payload files, including earlier JSON reports, per-position arrays, representation samples and machine-derived tables. Full matched scratch, move quality, engine/human summaries, probes, gradients, context interventions, frozen encoder, ALLIE distribution/history/behavior/error/temporal/scaling diagnostics, fine-tuning, engine adaptation and legacy campaigns are documented in [reproduction guide](docs/REPRODUCE.md). These external records are not transcribed or verified here; consult the actual ZIP for their numbers and original dates. The source manifest pins exact files and checksums.

- [Experimental data ZIP](https://github.com/fthyco/PlyAttention/releases/download/1.0.0/PlyAttention_Experimental_Data.zip)
- [Common 8k checkpoints](https://github.com/fthyco/PlyAttention/releases/download/1.0.0/8000steps.zip)
- [reproduction/artifacts.json](reproduction/artifacts.json); [reproduction/assets.json](reproduction/assets.json).

## 2026-12-07 — earlier pilot (historical run 47525565412)

Imported on this date; execution predates the scratch campaign. 4,000/1,000/2,000 train/validation/test; 200 steps; batch 64. Frozen encoder pilot, not scratch confirmation. Full original record below, including failed or weaker comparisons, all validation curves and test metrics.

Source: [experiments/results/pilot.json](experiments/results/pilot.json).

| Model | Seed | Parameters | Test NLL | Test accuracy | Top3 | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| BASE | 42 | 132096 | 1.6320946319275027 | 0.484 | 0.787 | 0.6507165879905223 |
| ACT | 42 | 199169 | 1.6536278064679764 | 0.4895 | 0.773 | 0.6625796155929565 |
| ACT-matched | 42 | 725231 | 1.5765792377477164 | 0.5115 | 0.792 | 0.6419607543945313 |
| CAH | 42 | 725249 | 1.6205712269154902 | 0.489 | 0.7965 | 0.6558416270315647 |
| BASE | 123 | 132096 | 1.5010018158044822 | 0.5105 | 0.804 | 0.6294674146771431 |
| ACT | 123 | 199169 | 1.5108659670017788 | 0.5055 | 0.798 | 0.6279466670155526 |
| ACT-matched | 123 | 725231 | 1.5143750481054576 | 0.499 | 0.807 | 0.6304391806423664 |
| CAH | 123 | 725249 | 1.522254183479523 | 0.5095 | 0.792 | 0.6318455803990364 |
| BASE | 456 | 132096 | 1.4870525681069016 | 0.5105 | 0.8035 | 0.6189789279401302 |
| ACT | 456 | 199169 | 1.5177091667896512 | 0.496 | 0.798 | 0.6305120333135128 |
| ACT-matched | 456 | 725231 | 1.5403309036969595 | 0.498 | 0.7885 | 0.6343428274393081 |
| CAH | 456 | 725249 | 1.63793262062972 | 0.49 | 0.7575 | 0.6534137322604656 |

<details>
<summary>Complete pilot JSON</summary>

```json
{
  "source": "https://database.lichess.org/standard/lichess_db_standard_rated_2026-06.pgn.zst",
  "checkpoint_sha256": "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f",
  "sizes": {
    "train": 4000,
    "val": 1000,
    "test": 2000
  },
  "sample_sha256": "7979c2adf438f4924177fba7fd7486b10448d38578a21044dc935bceb909f179",
  "steps": 200,
  "batch": 64,
  "seeds": [
    42,
    123,
    456
  ],
  "runs": [
    {
      "model": "BASE",
      "seed": 42,
      "parameters": 132096,
      "elapsed_train_and_validation_seconds": 2.9369259589999928,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.781541246533394,
          "accuracy": 0.325,
          "top3": 0.603,
          "brier": 0.8906474775671959
        },
        {
          "step": 25,
          "nll": 1.642318116109993,
          "accuracy": 0.488,
          "top3": 0.775,
          "brier": 0.6535927094221116
        },
        {
          "step": 50,
          "nll": 1.5629509601340397,
          "accuracy": 0.502,
          "top3": 0.789,
          "brier": 0.6330558154582977
        },
        {
          "step": 100,
          "nll": 1.542929199225371,
          "accuracy": 0.496,
          "top3": 0.801,
          "brier": 0.6414159098267556
        },
        {
          "step": 200,
          "nll": 1.622939407020851,
          "accuracy": 0.467,
          "top3": 0.784,
          "brier": 0.674410985827446
        }
      ],
      "test": {
        "nll": 1.6320946319275027,
        "accuracy": 0.484,
        "top3": 0.787,
        "brier": 0.6507165879905223
      }
    },
    {
      "model": "ACT",
      "seed": 42,
      "parameters": 199169,
      "elapsed_train_and_validation_seconds": 3.636126754000003,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.674475895166397,
          "accuracy": 0.292,
          "top3": 0.563,
          "brier": 0.8748165193200111
        },
        {
          "step": 25,
          "nll": 1.6888571192645467,
          "accuracy": 0.472,
          "top3": 0.738,
          "brier": 0.6659073811769486
        },
        {
          "step": 50,
          "nll": 1.6042509170210106,
          "accuracy": 0.494,
          "top3": 0.768,
          "brier": 0.6468141369223595
        },
        {
          "step": 100,
          "nll": 1.5946698031382511,
          "accuracy": 0.492,
          "top3": 0.778,
          "brier": 0.6515169771313667
        },
        {
          "step": 200,
          "nll": 1.6692165778383932,
          "accuracy": 0.46,
          "top3": 0.768,
          "brier": 0.6790341153144837
        }
      ],
      "test": {
        "nll": 1.6536278064679764,
        "accuracy": 0.4895,
        "top3": 0.773,
        "brier": 0.6625796155929565
      }
    },
    {
      "model": "ACT-matched",
      "seed": 42,
      "parameters": 725231,
      "elapsed_train_and_validation_seconds": 13.883615192999983,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.518520798206329,
          "accuracy": 0.33,
          "top3": 0.576,
          "brier": 0.8483124609589576
        },
        {
          "step": 25,
          "nll": 1.72492950867326,
          "accuracy": 0.459,
          "top3": 0.733,
          "brier": 0.673331324994564
        },
        {
          "step": 50,
          "nll": 1.652084530435266,
          "accuracy": 0.476,
          "top3": 0.751,
          "brier": 0.6625813771486282
        },
        {
          "step": 100,
          "nll": 1.6779183290470623,
          "accuracy": 0.484,
          "top3": 0.755,
          "brier": 0.6616553975939751
        },
        {
          "step": 200,
          "nll": 1.624484064502998,
          "accuracy": 0.489,
          "top3": 0.761,
          "brier": 0.6539959030747413
        }
      ],
      "test": {
        "nll": 1.5765792377477164,
        "accuracy": 0.5115,
        "top3": 0.792,
        "brier": 0.6419607543945313
      }
    },
    {
      "model": "CAH",
      "seed": 42,
      "parameters": 725249,
      "elapsed_train_and_validation_seconds": 14.551690833999999,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.533909771874547,
          "accuracy": 0.332,
          "top3": 0.59,
          "brier": 0.8518480025529861
        },
        {
          "step": 25,
          "nll": 1.739862341017928,
          "accuracy": 0.463,
          "top3": 0.734,
          "brier": 0.6782124785780906
        },
        {
          "step": 50,
          "nll": 1.6920734191652045,
          "accuracy": 0.49,
          "top3": 0.742,
          "brier": 0.6664467208385467
        },
        {
          "step": 100,
          "nll": 1.6187562746252733,
          "accuracy": 0.495,
          "top3": 0.772,
          "brier": 0.6471547322869301
        },
        {
          "step": 200,
          "nll": 1.6405369813439465,
          "accuracy": 0.485,
          "top3": 0.758,
          "brier": 0.6599134558439255
        }
      ],
      "test": {
        "nll": 1.6205712269154902,
        "accuracy": 0.489,
        "top3": 0.7965,
        "brier": 0.6558416270315647
      }
    },
    {
      "model": "BASE",
      "seed": 123,
      "parameters": 132096,
      "elapsed_train_and_validation_seconds": 2.9892636529999947,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.8595568194761873,
          "accuracy": 0.32,
          "top3": 0.587,
          "brier": 0.8962993735074997
        },
        {
          "step": 25,
          "nll": 1.6538629124168074,
          "accuracy": 0.489,
          "top3": 0.774,
          "brier": 0.6555752258896828
        },
        {
          "step": 50,
          "nll": 1.5864095065180155,
          "accuracy": 0.501,
          "top3": 0.785,
          "brier": 0.649293436229229
        },
        {
          "step": 100,
          "nll": 1.5273942324852106,
          "accuracy": 0.504,
          "top3": 0.806,
          "brier": 0.6299870194792747
        },
        {
          "step": 200,
          "nll": 1.5904115132671868,
          "accuracy": 0.508,
          "top3": 0.796,
          "brier": 0.6464332504868507
        }
      ],
      "test": {
        "nll": 1.5010018158044822,
        "accuracy": 0.5105,
        "top3": 0.804,
        "brier": 0.6294674146771431
      }
    },
    {
      "model": "ACT",
      "seed": 123,
      "parameters": 199169,
      "elapsed_train_and_validation_seconds": 3.7692844569999977,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.6457426717579366,
          "accuracy": 0.279,
          "top3": 0.518,
          "brier": 0.8630254276990891
        },
        {
          "step": 25,
          "nll": 1.699311836126959,
          "accuracy": 0.457,
          "top3": 0.742,
          "brier": 0.6781052321791649
        },
        {
          "step": 50,
          "nll": 1.6205292212386848,
          "accuracy": 0.476,
          "top3": 0.776,
          "brier": 0.6573821405172348
        },
        {
          "step": 100,
          "nll": 1.5552418830828973,
          "accuracy": 0.492,
          "top3": 0.784,
          "brier": 0.6404717792272567
        },
        {
          "step": 200,
          "nll": 1.5491650990545167,
          "accuracy": 0.508,
          "top3": 0.79,
          "brier": 0.6397425156831741
        }
      ],
      "test": {
        "nll": 1.5108659670017788,
        "accuracy": 0.5055,
        "top3": 0.798,
        "brier": 0.6279466670155526
      }
    },
    {
      "model": "ACT-matched",
      "seed": 123,
      "parameters": 725231,
      "elapsed_train_and_validation_seconds": 14.030435480999984,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.4038238251358273,
          "accuracy": 0.336,
          "top3": 0.614,
          "brier": 0.8244519162774085
        },
        {
          "step": 25,
          "nll": 1.6983176341962536,
          "accuracy": 0.461,
          "top3": 0.746,
          "brier": 0.6755254123806953
        },
        {
          "step": 50,
          "nll": 1.6664331945926534,
          "accuracy": 0.481,
          "top3": 0.751,
          "brier": 0.6683156964182854
        },
        {
          "step": 100,
          "nll": 1.576564529673269,
          "accuracy": 0.485,
          "top3": 0.791,
          "brier": 0.6444120968580246
        },
        {
          "step": 200,
          "nll": 1.547211008186321,
          "accuracy": 0.514,
          "top3": 0.798,
          "brier": 0.6373733209967614
        }
      ],
      "test": {
        "nll": 1.5143750481054576,
        "accuracy": 0.499,
        "top3": 0.807,
        "brier": 0.6304391806423664
      }
    },
    {
      "model": "CAH",
      "seed": 123,
      "parameters": 725249,
      "elapsed_train_and_validation_seconds": 14.397732910999991,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.47208526879549,
          "accuracy": 0.303,
          "top3": 0.576,
          "brier": 0.8352463588118553
        },
        {
          "step": 25,
          "nll": 1.7057874626819975,
          "accuracy": 0.461,
          "top3": 0.749,
          "brier": 0.6747196416854858
        },
        {
          "step": 50,
          "nll": 1.6147889852781663,
          "accuracy": 0.477,
          "top3": 0.767,
          "brier": 0.6560183275341988
        },
        {
          "step": 100,
          "nll": 1.5838481597951612,
          "accuracy": 0.486,
          "top3": 0.778,
          "brier": 0.646387378334999
        },
        {
          "step": 200,
          "nll": 1.5831992234479986,
          "accuracy": 0.483,
          "top3": 0.787,
          "brier": 0.6467801585793496
        }
      ],
      "test": {
        "nll": 1.522254183479523,
        "accuracy": 0.5095,
        "top3": 0.792,
        "brier": 0.6318455803990364
      }
    },
    {
      "model": "BASE",
      "seed": 456,
      "parameters": 132096,
      "elapsed_train_and_validation_seconds": 2.9157975150000084,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.9696078028976918,
          "accuracy": 0.232,
          "top3": 0.481,
          "brier": 0.9102041389942169
        },
        {
          "step": 25,
          "nll": 1.623332503700629,
          "accuracy": 0.498,
          "top3": 0.765,
          "brier": 0.6553056688904763
        },
        {
          "step": 50,
          "nll": 1.5619061231429223,
          "accuracy": 0.501,
          "top3": 0.788,
          "brier": 0.6355595018863678
        },
        {
          "step": 100,
          "nll": 1.531512048631408,
          "accuracy": 0.512,
          "top3": 0.791,
          "brier": 0.6318725113868713
        },
        {
          "step": 200,
          "nll": 1.4993420197005034,
          "accuracy": 0.505,
          "top3": 0.789,
          "brier": 0.6240072177052498
        }
      ],
      "test": {
        "nll": 1.4870525681069016,
        "accuracy": 0.5105,
        "top3": 0.8035,
        "brier": 0.6189789279401302
      }
    },
    {
      "model": "ACT",
      "seed": 456,
      "parameters": 199169,
      "elapsed_train_and_validation_seconds": 3.61597959300002,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.735093772172928,
          "accuracy": 0.311,
          "top3": 0.535,
          "brier": 0.880043566763401
        },
        {
          "step": 25,
          "nll": 1.7160060341535137,
          "accuracy": 0.474,
          "top3": 0.732,
          "brier": 0.6742737661004067
        },
        {
          "step": 50,
          "nll": 1.6156220860892136,
          "accuracy": 0.492,
          "top3": 0.774,
          "brier": 0.6475589029192924
        },
        {
          "step": 100,
          "nll": 1.6396790728390624,
          "accuracy": 0.495,
          "top3": 0.768,
          "brier": 0.6561786302924156
        },
        {
          "step": 200,
          "nll": 1.5234877344485722,
          "accuracy": 0.505,
          "top3": 0.778,
          "brier": 0.6276661769151688
        }
      ],
      "test": {
        "nll": 1.5177091667896512,
        "accuracy": 0.496,
        "top3": 0.798,
        "brier": 0.6305120333135128
      }
    },
    {
      "model": "ACT-matched",
      "seed": 456,
      "parameters": 725231,
      "elapsed_train_and_validation_seconds": 14.050595740999995,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.3745300829559564,
          "accuracy": 0.347,
          "top3": 0.619,
          "brier": 0.8173490225672722
        },
        {
          "step": 25,
          "nll": 1.7168883778035815,
          "accuracy": 0.472,
          "top3": 0.739,
          "brier": 0.6737177903056145
        },
        {
          "step": 50,
          "nll": 1.612875105422223,
          "accuracy": 0.486,
          "top3": 0.77,
          "brier": 0.647271117925644
        },
        {
          "step": 100,
          "nll": 1.6871922008229012,
          "accuracy": 0.496,
          "top3": 0.762,
          "brier": 0.6668390503525734
        },
        {
          "step": 200,
          "nll": 1.528010428752823,
          "accuracy": 0.514,
          "top3": 0.783,
          "brier": 0.627861951828003
        }
      ],
      "test": {
        "nll": 1.5403309036969595,
        "accuracy": 0.498,
        "top3": 0.7885,
        "brier": 0.6343428274393081
      }
    },
    {
      "model": "CAH",
      "seed": 456,
      "parameters": 725249,
      "elapsed_train_and_validation_seconds": 14.338849754999984,
      "validation_curve": [
        {
          "step": 1,
          "nll": 2.561829686269164,
          "accuracy": 0.321,
          "top3": 0.561,
          "brier": 0.8502583743929863
        },
        {
          "step": 25,
          "nll": 1.7297429958391004,
          "accuracy": 0.468,
          "top3": 0.721,
          "brier": 0.6753257209062576
        },
        {
          "step": 50,
          "nll": 1.658294509526866,
          "accuracy": 0.488,
          "top3": 0.766,
          "brier": 0.6548216378688813
        },
        {
          "step": 100,
          "nll": 1.6220230154352029,
          "accuracy": 0.49,
          "top3": 0.762,
          "brier": 0.6483573519587517
        },
        {
          "step": 200,
          "nll": 1.6421653898204458,
          "accuracy": 0.48,
          "top3": 0.76,
          "brier": 0.6525358095169067
        }
      ],
      "test": {
        "nll": 1.63793262062972,
        "accuracy": 0.49,
        "top3": 0.7575,
        "brier": 0.6534137322604656
      }
    }
  ],
  "official_reference": {
    "nll": 1.3382707827495905,
    "accuracy": 0.562,
    "top3": 0.8395,
    "brier": 0.5728843608796597
  },
  "workflow_run": 47525565412
}

```

</details>

## 2026-12-07 — preliminary parity and synthetic smoke (historical run 47524743875)

Source: [experiments/results/p0.json](experiments/results/p0.json). Synthetic-only smoke is not predictive evidence. Includes original parity, transfer checks, training curves and regression-test status.

```json
{
  "status": "passed",
  "checkpoint_sha256": "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f",
  "torch": "2.15.0+cpu",
  "positions": 36,
  "parity_max_abs": {
    "ACT_encoder": 0,
    "ACT_wdl": 0,
    "ACT_ponder": 0,
    "CAH_encoder": 0,
    "CAH_wdl": 0,
    "CAH_ponder": 0,
    "cached_base_logits": 0.00000762939453125
  },
  "transfers": [
    {
      "loaded_keys": 153,
      "expected_keys": 153,
      "missing_keys": [],
      "unexpected_keys": [],
      "shape_mismatch_keys": [],
      "excluded_policy_keys": [
        "proj_sq_from.weight",
        "proj_sq_to.weight",
        "promo_bias_proj.weight"
      ],
      "strict": true
    },
    {
      "loaded_keys": 153,
      "expected_keys": 153,
      "missing_keys": [],
      "unexpected_keys": [],
      "shape_mismatch_keys": [],
      "excluded_policy_keys": [
        "proj_sq_from.weight",
        "proj_sq_to.weight",
        "promo_bias_proj.weight"
      ],
      "strict": true
    }
  ],
  "synthetic_only": true,
  "smoke": {
    "BASE": {
      "parameters": 132096,
      "initial_loss": 3.288383722305298,
      "final_loss": 0.03546236455440521,
      "losses": [
        3.288383722305298,
        2.9830949306488037,
        2.8038113117218018,
        2.637742280960083,
        2.462447166442871,
        2.300826072692871,
        2.153123378753662,
        2.0082201957702637,
        1.866525411605835,
        1.7326377630233765,
        1.6035692691802979,
        1.475257396697998,
        1.3502233028411865,
        1.2310442924499512,
        1.1152411699295044,
        1.0045297145843506,
        0.9024734497070312,
        0.8039098381996155,
        0.7089124917984009,
        0.6226242780685425,
        0.5430954694747925,
        0.4722362756729126,
        0.4114932417869568,
        0.356933057308197,
        0.3089660406112671,
        0.26721784472465515,
        0.22945870459079742,
        0.19668875634670258,
        0.16925403475761414,
        0.1456901729106903,
        0.125649094581604,
        0.109059177339077,
        0.09499674290418625,
        0.08283589035272598,
        0.07256775349378586,
        0.06400390714406967,
        0.05666041374206543,
        0.050202082842588425,
        0.04455225169658661,
        0.039675209671258926,
        0.03546236455440521
      ]
    },
    "ACT": {
      "parameters": 199169,
      "initial_loss": 3.441777229309082,
      "final_loss": 0.0013706446625292301,
      "losses": [
        3.441777229309082,
        2.986175537109375,
        2.7868764400482178,
        2.5934431552886963,
        2.4161458015441895,
        2.2526907920837402,
        2.0830392837524414,
        1.8992295265197754,
        1.713544249534607,
        1.5146077871322632,
        1.2965788841247559,
        1.074628233909607,
        0.8555737733840942,
        0.6416887640953064,
        0.463833212852478,
        0.3280397653579712,
        0.2296999841928482,
        0.17095834016799927,
        0.1304185688495636,
        0.10271831601858139,
        0.08197994530200958,
        0.06417176127433777,
        0.04952109605073929,
        0.038127049803733826,
        0.029224127531051636,
        0.022336747497320175,
        0.01718416064977646,
        0.013402885757386684,
        0.010595510713756084,
        0.008455418981611729,
        0.00679780775681138,
        0.005515279248356819,
        0.0045289574190974236,
        0.0037695334758609533,
        0.003177973674610257,
        0.002708651591092348,
        0.002329444047063589,
        0.002018718747422099,
        0.0017618549754843116,
        0.0015484592877328396,
        0.0013706446625292301
      ]
    },
    "ACT-matched": {
      "parameters": 725231,
      "initial_loss": 3.2879140377044678,
      "final_loss": 0.00029382712091319263,
      "losses": [
        3.2879140377044678,
        2.976611375808716,
        2.6737167835235596,
        2.469841718673706,
        2.2074835300445557,
        1.9919365644454956,
        1.7033275365829468,
        1.4918947219848633,
        1.180943250656128,
        0.9478642344474792,
        0.6829338073730469,
        0.4412761926651001,
        0.33796390891075134,
        0.18601815402507782,
        0.12879678606987,
        0.06052352860569954,
        0.0414416640996933,
        0.037013571709394455,
        0.02323937974870205,
        0.01740914024412632,
        0.01590149477124214,
        0.01298742275685072,
        0.010803814977407455,
        0.008869496174156666,
        0.007518396712839603,
        0.0065821013413369656,
        0.005678012501448393,
        0.0046476698480546474,
        0.003584238700568676,
        0.002644340507686138,
        0.001918009016662836,
        0.001409301650710404,
        0.0010728306369856,
        0.0008544473676010966,
        0.0007100311922840774,
        0.0006084307096898556,
        0.0005295040318742394,
        0.0004618255188688636,
        0.00040032435208559036,
        0.00034406440681777894,
        0.00029382712091319263
      ]
    },
    "CAH": {
      "parameters": 725249,
      "initial_loss": 3.4293880462646484,
      "final_loss": 0.00016046006930992007,
      "losses": [
        3.4293880462646484,
        2.9459433555603027,
        2.726743221282959,
        2.5380144119262695,
        2.3342061042785645,
        2.0919878482818604,
        1.8169244527816772,
        1.4743350744247437,
        1.0877876281738281,
        0.81153804063797,
        1.232041358947754,
        0.40732046961784363,
        0.7061477899551392,
        0.4169861376285553,
        0.2356145679950714,
        0.3101138472557068,
        0.1543087214231491,
        0.11307801306247711,
        0.07278647273778915,
        0.03650074824690819,
        0.02572030946612358,
        0.02820061892271042,
        0.02419200912117958,
        0.009715266525745392,
        0.004674007184803486,
        0.0036228324752300978,
        0.0035934816114604473,
        0.003263689810410142,
        0.0029503332916647196,
        0.0029473945032805204,
        0.002789508318528533,
        0.0021349939052015543,
        0.0013595536584034562,
        0.0008331764256581664,
        0.0005428903386928141,
        0.00038646720349788666,
        0.0002975196111947298,
        0.00024283397942781448,
        0.0002063773135887459,
        0.0001803296327125281,
        0.00016046006930992007
      ]
    }
  },
  "workflow_run": 47524743875,
  "regression_tests": 20
}

```

## Provenance

[reproduction/artifacts.json](reproduction/artifacts.json) · [reproduction/assets.json](reproduction/assets.json) · [Source manifest](reproduction/source-manifest.json) · [Reproduction](docs/REPRODUCE.md).
