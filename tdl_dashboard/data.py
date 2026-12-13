"""All numbers shown in the dashboard, transcribed from
'TDL_Anomaly_Detection_Results_Report.pdf' (report date 13 Dec 2026).
Nothing here is recomputed from raw score arrays: the archive does not ship labels."""
from io import StringIO

import pandas as pd

MACHINES = ["M1-1", "M1-2", "M2-1", "M3-1"]
MODELS = ["Isolation Forest", "PCA", "GDN", "HLSAD", "Branch A", "Branch B", "Fusion A+B"]
LOC_MODELS = ["PCA", "GDN", "Branch A", "Branch B", "Fusion A+B"]

COLORS = {
    "Isolation Forest": "#94A3B8",
    "PCA": "#D9A441",
    "GDN": "#2A9D8F",
    "HLSAD": "#C4C9D1",
    "Branch A": "#4C51BF",
    "Branch B": "#9F5BB8",
    "Fusion A+B": "#E0527A",
}
INK = "#1C2536"
GOOD = "#2E7D5B"
BAD = "#B3402E"
WARN = "#B7791F"
MUTED = "#6B7585"

ANOMALY_RATIO = dict(zip(MACHINES, [0.0946, 0.0229, 0.0494, 0.0107]))
CHANCE_HIT100 = dict(zip(MACHINES, [0.321, 0.200, 0.205, 0.308]))

# ---------------------------------------------------------------- detection (Tables 6.1 / 6.2)
# model -> (means per machine, std per machine or None)
AUPRC = {
    "Isolation Forest": ([0.356, 0.333, 0.320, 0.305], [0.016, 0.008, 0.021, 0.029]),
    "PCA": ([0.467, 0.212, 0.149, 0.679], None),
    "GDN": ([0.746, 0.161, 0.202, 0.522], [0.043, 0.030, 0.032, 0.065]),
    "HLSAD": ([0.072, 0.018, 0.045, 0.007], None),
    "Branch A": ([0.458, 0.153, 0.119, 0.272], [0.003, 0.004, 0.001, 0.032]),
    "Branch B": ([0.310, 0.100, 0.193, 0.178], [0.025, 0.002, 0.010, 0.020]),
    "Fusion A+B": ([0.490, 0.156, 0.193, 0.316], [0.008, 0.001, 0.004, 0.033]),
}
ROC = {
    "Isolation Forest": ([0.837, 0.940, 0.806, 0.612], [0.006, 0.004, 0.006, 0.018]),
    "PCA": ([0.851, 0.844, 0.609, 0.831], None),
    "GDN": ([0.933, 0.857, 0.719, 0.906], [0.011, 0.008, 0.016, 0.005]),
    "HLSAD": ([0.397, 0.405, 0.426, 0.283], None),
    "Branch A": ([0.866, 0.828, 0.640, 0.757], [0.001, 0.008, 0.002, 0.010]),
    "Branch B": ([0.773, 0.803, 0.723, 0.954], [0.017, 0.016, 0.011, 0.006]),
    "Fusion A+B": ([0.889, 0.864, 0.742, 0.925], [0.005, 0.007, 0.007, 0.028]),
}
SEEDS = {"Isolation Forest": 3, "PCA": 1, "GDN": 3, "HLSAD": 1, "Branch A": 3, "Branch B": 3, "Fusion A+B": 3}

# ---------------------------------------------------------------- localization (Tables 7.1 / 7.2)
HIT100 = {
    "PCA": ([0.509, 0.666, 0.206, 0.617], None),
    "GDN": ([0.668, 0.521, 0.428, 0.719], [0.032, 0.146, 0.023, 0.049]),
    "Branch A": ([0.819, 0.695, 0.560, 0.822], [0.035, 0.003, 0.004, 0.075]),
    "Branch B": ([0.603, 0.422, 0.387, 0.372], [0.036, 0.015, 0.007, 0.011]),
    "Fusion A+B": ([0.816, 0.693, 0.566, 0.738], [0.031, 0.010, 0.016, 0.020]),
}
HIT150 = {
    "PCA": ([0.674, 0.763, 0.274, 0.796], None),
    "GDN": ([0.792, 0.661, 0.585, 0.919], [0.028, 0.109, 0.023, 0.058]),
    "Branch A": ([0.897, 0.814, 0.685, 1.000], [0.016, 0.007, 0.016, 0.000]),
    "Branch B": ([0.798, 0.498, 0.510, 0.576], [0.020, 0.005, 0.008, 0.026]),
    "Fusion A+B": ([0.903, 0.819, 0.697, 0.911], [0.008, 0.006, 0.008, 0.051]),
}
TOPK = pd.DataFrame(
    [
        ["PCA", 0.735, 0.535, 0.463, 0.181, 0.309, 0.384],
        ["GDN", 0.641, 0.586, 0.555, 0.150, 0.343, 0.471],
        ["Branch A", 0.797, 0.720, 0.660, 0.188, 0.411, 0.559],
        ["Branch B", 0.565, 0.478, 0.449, 0.123, 0.252, 0.380],
        ["Fusion A+B", 0.785, 0.701, 0.643, 0.187, 0.395, 0.550],
    ],
    columns=["Model", "P@1", "P@3", "P@5", "R@1", "R@3", "R@5"],
)
MW_EFFECT = pd.DataFrame(
    [
        ["PCA", 0.499, 0.453, 0.627, 0.588],
        ["GDN", 0.584, 0.556, 0.739, 0.720],
        ["Branch A", 0.724, 0.704, 0.849, 0.839],
        ["Branch B", 0.446, 0.416, 0.595, 0.565],
        ["Fusion A+B", 0.703, 0.676, 0.832, 0.817],
    ],
    columns=["Model", "Hit@100% all", "Hit@100% no machine-wide", "Hit@150% all", "Hit@150% no machine-wide"],
)

# ---------------------------------------------------------------- threshold metrics (Table 6.3, Fig 6.4)
THRESHOLD = pd.DataFrame(
    [
        ["Isolation Forest", 0.297, 0.439, 0.280, 0.552, 0.225, 3, 1],
        ["PCA", 0.203, 0.456, 0.195, 0.545, 0.157, 2, 6],
        ["GDN", 0.245, 0.458, 0.220, 0.600, 0.137, 1, 3],
        ["HLSAD", 0.015, 0.005, 0.008, 0.074, 0.012, 7, 7],
        ["Branch A", 0.286, 0.281, 0.196, 0.703, 0.072, 5, 5],
        ["Branch B", 0.252, 0.447, 0.246, 0.488, 0.072, 6, 2],
        ["Fusion A+B", 0.256, 0.404, 0.216, 0.636, 0.093, 4, 4],
    ],
    columns=["Model", "Precision", "Recall", "F1", "PA-F1", "Alert ratio", "AUPRC rank", "F1 rank"],
)
ALERT = {  # % of test steps flagged at validation-q0.99
    "Isolation Forest": [16.5, 1.6, 3.8, 67.9],
    "PCA": [34.2, 1.3, 2.4, 25.0],
    "GDN": [49.1, 1.1, 0.9, 3.8],
    "HLSAD": [1.7, 0.5, 1.8, 0.6],
    "Branch A": [6.9, 1.1, 0.8, 19.9],
    "Branch B": [6.1, 3.5, 4.3, 14.8],
    "Fusion A+B": [8.2, 2.3, 1.4, 25.4],
}

SEED_STD = pd.DataFrame(
    [
        ["Isolation Forest", 0.019, None],
        ["GDN", 0.042, 0.063],
        ["Branch A", 0.010, 0.029],
        ["Branch B", 0.014, 0.018],
        ["Fusion A+B", 0.011, 0.019],
    ],
    columns=["Model", "AUPRC std over seeds", "Hit@100% std over seeds"],
)

# ---------------------------------------------------------------- dataset (Table 3.1)
DATASET = pd.DataFrame(
    [
        ["machine-1-1", 38, 30, 8, 28479, 28479, 0.0946, 8, 1, "2 / 433 / 721"],
        ["machine-1-2", 38, 33, 5, 23694, 23694, 0.0229, 10, 0, "3 / 53 / 156"],
        ["machine-2-1", 38, 33, 5, 23693, 23694, 0.0494, 13, 1, "8 / 26 / 452"],
        ["machine-3-1", 38, 30, 8, 28700, 28700, 0.0107, 4, 1, "21 / 78 / 131"],
    ],
    columns=["Machine", "Channels", "Sensors kept", "Dropped", "Train steps", "Test steps",
             "Anomaly ratio", "Graded events", "Machine-wide", "Event length min / median / max"],
)

# ---------------------------------------------------------------- 35 graded events (Appendix D.1)
EVENTS = pd.DataFrame(
    [
        ("M1-1", 0, 7, 30, 546, 0, 0.233, 0.286, 0.333, 0.714, 0.333, 0.714),
        ("M1-1", 1, 29, 30, 554, 1, 0.967, 0.966, 0.977, 0.966, 0.977, 0.966),
        ("M1-1", 2, 8, 30, 457, 0, 0.267, 0.250, 0.292, 0.500, 0.500, 0.500),
        ("M1-1", 3, 14, 30, 721, 0, 0.467, 0.500, 0.571, 0.595, 0.619, 0.571),
        ("M1-1", 4, 7, 30, 409, 0, 0.233, 0.571, 0.667, 0.857, 0.476, 0.857),
        ("M1-1", 5, 4, 30, 3, 0, 0.133, 0.500, 0.917, 0.917, 0.583, 0.917),
        ("M1-1", 6, 4, 30, 2, 0, 0.133, 0.500, 0.833, 1.000, 0.583, 1.000),
        ("M1-1", 7, 4, 30, 2, 0, 0.133, 0.500, 0.750, 1.000, 0.750, 1.000),
        ("M1-2", 0, 6, 33, 59, 0, 0.182, 1.000, 0.722, 0.667, 0.167, 0.611),
        ("M1-2", 1, 1, 33, 5, 0, 0.030, 1.000, 0.667, 1.000, 1.000, 1.000),
        ("M1-2", 2, 14, 33, 76, 0, 0.424, 0.500, 0.738, 0.714, 0.357, 0.714),
        ("M1-2", 3, 1, 33, 3, 0, 0.030, 1.000, 0.667, 1.000, 1.000, 1.000),
        ("M1-2", 4, 2, 33, 65, 0, 0.061, 0.500, 0.333, 0.500, 0.000, 0.500),
        ("M1-2", 5, 8, 33, 48, 0, 0.242, 0.500, 0.542, 0.625, 0.250, 0.583),
        ("M1-2", 6, 14, 33, 156, 0, 0.424, 0.429, 0.500, 0.595, 0.500, 0.667),
        ("M1-2", 7, 6, 33, 36, 0, 0.182, 0.333, 0.389, 0.500, 0.167, 0.500),
        ("M1-2", 8, 4, 33, 72, 0, 0.121, 1.000, 0.083, 0.750, 0.250, 0.750),
        ("M1-2", 9, 10, 33, 22, 0, 0.303, 0.400, 0.567, 0.600, 0.533, 0.600),
        ("M2-1", 0, 5, 33, 22, 0, 0.152, 0.200, 0.000, 0.000, 0.267, 0.000),
        ("M2-1", 1, 5, 33, 54, 0, 0.152, 0.200, 0.800, 1.000, 0.200, 1.000),
        ("M2-1", 2, 7, 33, 46, 0, 0.212, 0.143, 0.762, 1.000, 0.286, 1.000),
        ("M2-1", 3, 3, 33, 26, 0, 0.091, 0.000, 0.333, 0.667, 0.111, 0.667),
        ("M2-1", 4, 5, 33, 8, 0, 0.152, 0.200, 0.133, 0.933, 0.467, 0.800),
        ("M2-1", 5, 4, 33, 452, 0, 0.121, 0.000, 0.417, 0.500, 0.417, 0.583),
        ("M2-1", 6, 11, 33, 17, 0, 0.333, 0.636, 0.576, 0.758, 0.606, 0.818),
        ("M2-1", 7, 5, 33, 33, 0, 0.152, 0.200, 0.800, 1.000, 0.667, 1.000),
        ("M2-1", 8, 5, 33, 75, 0, 0.152, 0.200, 0.067, 0.000, 0.067, 0.067),
        ("M2-1", 9, 3, 33, 16, 0, 0.091, 0.000, 0.000, 0.000, 0.111, 0.000),
        ("M2-1", 10, 2, 33, 21, 0, 0.061, 0.000, 0.500, 0.500, 0.500, 0.500),
        ("M2-1", 11, 5, 33, 12, 0, 0.152, 0.000, 0.333, 0.000, 0.467, 0.000),
        ("M2-1", 12, 28, 33, 388, 1, 0.848, 0.893, 0.845, 0.929, 0.869, 0.929),
        ("M3-1", 0, 12, 30, 31, 0, 0.400, 0.417, 0.639, 1.000, 0.667, 1.000),
        ("M3-1", 1, 2, 30, 131, 0, 0.067, 1.000, 0.833, 0.833, 0.000, 0.500),
        ("M3-1", 2, 8, 30, 21, 0, 0.267, 0.250, 0.583, 0.542, 0.375, 0.542),
        ("M3-1", 3, 15, 30, 125, 1, 0.500, 0.800, 0.822, 0.911, 0.444, 0.911),
    ],
    columns=["Machine", "Event", "Affected", "Sensors", "Steps", "MW", "Chance",
             "PCA", "GDN", "Branch A", "Branch B", "Fusion A+B"],
)
EVENTS["Label"] = EVENTS.apply(lambda r: f"{r.Machine} ev{r.Event}" + (" (MW)" if r.MW else ""), axis=1)

# Table 8.1
COMPARISONS = pd.DataFrame(
    [
        ["All events", "Branch A", "GDN", 35, 24, 5, 6, 0.145, 0.080, 0.215, 0.0001],
        ["All events", "Fusion A+B", "GDN", 35, 23, 6, 6, 0.136, 0.069, 0.207, 0.0007],
        ["All events", "Branch A", "PCA", 35, 24, 6, 5, 0.234, 0.131, 0.339, 0.0006],
        ["All events", "GDN", "PCA", 35, 23, 1, 11, 0.089, -0.016, 0.191, 0.0575],
        ["All events", "Branch A", "Fusion A+B", 35, 5, 26, 4, 0.009, -0.010, 0.033, 1.0000],
        ["No machine-wide", "Branch A", "GDN", 32, 22, 5, 5, 0.154, 0.082, 0.231, 0.0003],
        ["No machine-wide", "Fusion A+B", "GDN", 32, 21, 6, 5, 0.144, 0.070, 0.220, 0.0014],
        ["No machine-wide", "Branch A", "PCA", 32, 22, 5, 5, 0.252, 0.144, 0.365, 0.0007],
        ["No machine-wide", "GDN", "PCA", 32, 21, 1, 10, 0.098, -0.016, 0.206, 0.0571],
        ["No machine-wide", "Branch A", "Fusion A+B", 32, 5, 23, 4, 0.010, -0.011, 0.036, 1.0000],
    ],
    columns=["Subset", "Model", "Versus", "Events", "Better", "Equal", "Worse",
             "Mean diff", "CI low", "CI high", "Wilcoxon p"],
)

# ---------------------------------------------------------------- criteria F1-F4 (Table 9.1)
CRITERIA = [
    ("F1", "Fused AUPRC beats best branch", [(0.490, 0.458), (0.156, 0.153), (0.193, 0.193), (0.316, 0.272)],
     [True, True, False, True], "HOLDS"),
    ("F2", "Fused Hit@100% keeps Branch A's", [(0.816, 0.819), (0.693, 0.695), (0.566, 0.560), (0.738, 0.822)],
     [True, True, True, False], "HOLDS"),
    ("F3", "Fused AUPRC beats fused without triangles", [(0.490, 0.494), (0.156, 0.164), (0.193, 0.202), (0.316, 0.347)],
     [False, False, False, False], "DOES NOT HOLD"),
    ("F4", "Fused AUPRC beats fused on random pairs", [(0.490, 0.488), (0.156, 0.173), (0.193, 0.225), (0.316, 0.332)],
     [True, False, False, False], "DOES NOT HOLD"),
]

# ---------------------------------------------------------------- topology ablations (Tables 10.1 - 10.3)
VARIANTS = ["Real complex", "No triangles", "Random pairs"]
VARIANT_COLORS = {"Real complex": "#4C51BF", "No triangles": "#E8923C", "Random pairs": "#2A9D8F"}
ABLATION = {
    "Branch B validation error (lower is better)": [[0.0161, 0.0294, 0.0285], [0.0199, 0.0284, 0.0251],
                                                    [0.0154, 0.0222, 0.0217], [0.0140, 0.0251, 0.0211]],
    "Branch B gain over 'usual' (%)": [[68.2, 41.9, 57.6], [55.1, 35.8, 17.1], [52.0, 30.7, 18.7], [67.1, 40.9, 43.4]],
    "Branch B alone: AUPRC": [[0.310, 0.307, 0.343], [0.100, 0.083, 0.105], [0.193, 0.198, 0.233], [0.178, 0.216, 0.175]],
    "Branch B alone: Hit@100%": [[0.603, 0.598, 0.412], [0.422, 0.437, 0.379], [0.387, 0.354, 0.311], [0.372, 0.437, 0.536]],
    "Fused AUPRC": [[0.490, 0.494, 0.488], [0.156, 0.164, 0.173], [0.193, 0.202, 0.225], [0.316, 0.347, 0.332]],
    "Fused ROC-AUC": [[0.889, 0.894, 0.881], [0.864, 0.855, 0.868], [0.742, 0.757, 0.756], [0.925, 0.919, 0.909]],
    "Fused Hit@100%": [[0.816, 0.821, 0.819], [0.693, 0.696, 0.670], [0.566, 0.565, 0.567], [0.738, 0.738, 0.780]],
}
RANDOM_GRAPHS = pd.DataFrame(
    [
        ("M1-1", 0, 74, 16, 52, 25.7), ("M1-1", 1, 74, 23, 52, 27.0), ("M1-1", 2, 74, 22, 52, 28.4),
        ("M1-2", 0, 72, 15, 43, 16.7), ("M1-2", 1, 72, 10, 43, 19.4), ("M1-2", 2, 72, 9, 43, 18.1),
        ("M2-1", 0, 75, 16, 51, 16.0), ("M2-1", 1, 75, 11, 51, 22.7), ("M2-1", 2, 75, 13, 51, 17.3),
        ("M3-1", 0, 70, 19, 41, 21.4), ("M3-1", 1, 70, 15, 41, 28.6), ("M3-1", 2, 70, 25, 41, 20.0),
    ],
    columns=["Machine", "Seed", "Edges", "Triangles (random)", "Triangles (real)", "Real edges kept (%)"],
)

# ---------------------------------------------------------------- robustness, seed 0 (Appendix C, step 21)
_ROB = """machine condition a_auprc b_auprc f_auprc g_auprc p_auprc a_hit b_hit f_hit g_hit p_hit
M1-1 clean 0.463 0.346 0.500 0.693 0.467 0.793 0.551 0.793 0.627 0.509
M1-1 noise_0.25 0.392 0.073 0.092 0.681 0.461 0.706 0.161 0.493 0.514 0.509
M1-1 noise_0.5 0.291 0.082 0.101 0.409 0.445 0.647 0.165 0.304 0.456 0.482
M1-1 missing_10% 0.451 0.372 0.497 0.613 0.413 0.732 0.194 0.478 0.547 0.585
M1-1 missing_25% 0.458 0.304 0.441 0.746 0.397 0.860 0.156 0.237 0.549 0.377
M1-2 clean 0.157 0.102 0.155 0.161 0.212 0.700 0.429 0.707 0.654 0.666
M1-2 noise_0.25 0.152 0.015 0.091 0.148 0.204 0.693 0.143 0.643 0.571 0.650
M1-2 noise_0.5 0.132 0.013 0.079 0.132 0.194 0.644 0.129 0.525 0.544 0.669
M1-2 missing_10% 0.153 0.090 0.147 0.159 0.248 0.678 0.308 0.630 0.604 0.634
M1-2 missing_25% 0.146 0.062 0.132 0.181 0.293 0.668 0.221 0.509 0.672 0.641
M2-1 clean 0.117 0.206 0.193 0.160 0.149 0.555 0.377 0.555 0.461 0.206
M2-1 noise_0.25 0.115 0.030 0.031 0.106 0.144 0.555 0.233 0.288 0.450 0.224
M2-1 noise_0.5 0.104 0.028 0.029 0.092 0.139 0.532 0.182 0.199 0.431 0.234
M2-1 missing_10% 0.116 0.162 0.183 0.161 0.148 0.572 0.132 0.256 0.464 0.197
M2-1 missing_25% 0.114 0.065 0.104 0.158 0.219 0.523 0.206 0.215 0.430 0.305
M3-1 clean 0.246 0.151 0.270 0.476 0.679 0.858 0.356 0.733 0.652 0.617
M3-1 noise_0.25 0.232 0.024 0.072 0.473 0.680 0.733 0.360 0.487 0.621 0.617
M3-1 noise_0.5 0.197 0.013 0.048 0.453 0.681 0.713 0.360 0.477 0.669 0.658
M3-1 missing_10% 0.250 0.015 0.212 0.376 0.624 0.852 0.523 0.577 0.758 0.704
M3-1 missing_25% 0.277 0.011 0.198 0.395 0.583 0.848 0.529 0.498 0.669 0.762"""
_rob = pd.read_csv(StringIO(_ROB), sep=r"\s+")
_names = {"a": "Branch A", "b": "Branch B", "f": "Fusion A+B", "g": "GDN", "p": "PCA"}
ROBUST = pd.concat(
    [
        _rob[["machine", "condition", f"{k}_auprc", f"{k}_hit"]]
        .rename(columns={f"{k}_auprc": "AUPRC", f"{k}_hit": "Hit@100%", "machine": "Machine", "condition": "Condition"})
        .assign(Model=v)
        for k, v in _names.items()
    ],
    ignore_index=True,
)
CONDITIONS = ["clean", "noise_0.25", "noise_0.5", "missing_10%", "missing_25%"]
CONDITION_LABELS = {"clean": "Clean", "noise_0.25": "Noise 0.25", "noise_0.5": "Noise 0.5",
                    "missing_10%": "10% sensors dead", "missing_25%": "25% sensors dead"}

# ---------------------------------------------------------------- complex selection (Appendix E)
_KSEL = """machine k floor edges tri iso comp eit es_raw es_chance es_above ts_raw ts_chance ts_above
M1-1 3 none 74 52 0 1 0.960 0.495 0.093 0.402 0.394 0.006 0.388
M1-1 3 0.1 67 48 0 2 0.940 0.578 0.081 0.497 0.429 0.006 0.423
M1-1 3 0.2 61 45 1 4 0.934 0.562 0.077 0.485 0.413 0.005 0.407
M1-1 4 none 99 114 0 1 0.960 0.470 0.128 0.343 0.396 0.013 0.383
M1-1 4 0.1 87 101 0 2 0.954 0.574 0.108 0.466 0.438 0.011 0.426
M1-1 4 0.2 80 96 1 4 0.950 0.573 0.103 0.470 0.430 0.011 0.418
M1-1 5 none 122 177 0 1 0.951 0.447 0.165 0.282 0.300 0.021 0.279
M1-1 5 0.1 105 161 0 2 0.971 0.537 0.136 0.400 0.341 0.019 0.321
M1-1 5 0.2 97 155 1 4 0.969 0.543 0.129 0.414 0.339 0.019 0.320
M1-1 6 none 146 278 0 1 0.959 0.472 0.203 0.270 0.307 0.033 0.273
M1-1 6 0.1 124 244 0 2 0.976 0.547 0.165 0.383 0.358 0.029 0.329
M1-1 6 0.2 115 234 1 4 0.974 0.560 0.155 0.405 0.359 0.029 0.330
M1-1 7 none 169 394 0 1 0.959 0.509 0.241 0.268 0.338 0.048 0.289
M1-1 7 0.1 142 341 0 2 0.979 0.564 0.192 0.373 0.383 0.041 0.342
M1-1 7 0.2 132 325 1 4 0.977 0.580 0.181 0.399 0.387 0.041 0.346
M1-1 8 none 190 519 0 1 0.979 0.512 0.283 0.229 0.319 0.068 0.252
M1-1 8 0.1 158 439 0 2 0.987 0.552 0.221 0.331 0.360 0.057 0.303
M1-1 8 0.2 147 418 1 4 0.980 0.568 0.209 0.359 0.367 0.056 0.311
M1-2 3 none 72 43 0 1 0.861 0.614 0.072 0.542 0.596 0.004 0.592
M1-2 3 0.1 56 38 3 7 0.946 0.761 0.059 0.702 0.682 0.003 0.678
M1-2 3 0.2 49 33 5 9 0.918 0.741 0.050 0.691 0.718 0.003 0.715
M1-2 4 none 93 82 0 1 0.957 0.600 0.095 0.505 0.473 0.008 0.466
M1-2 4 0.1 70 63 3 5 0.971 0.726 0.073 0.653 0.623 0.006 0.618
M1-2 4 0.2 60 51 5 7 0.933 0.694 0.061 0.633 0.588 0.005 0.583
M1-2 5 none 114 125 0 1 0.983 0.597 0.117 0.480 0.497 0.013 0.485
M1-2 5 0.1 84 93 3 5 0.952 0.704 0.086 0.618 0.710 0.008 0.702
M1-2 5 0.2 69 71 5 7 0.927 0.700 0.069 0.631 0.735 0.007 0.728
M1-2 6 none 137 181 0 1 0.985 0.561 0.147 0.414 0.411 0.018 0.392
M1-2 6 0.1 99 127 3 5 0.960 0.650 0.103 0.547 0.560 0.012 0.548
M1-2 6 0.2 77 92 5 7 0.948 0.678 0.076 0.602 0.651 0.008 0.643
M1-2 7 none 161 263 0 1 1.000 0.538 0.178 0.360 0.343 0.025 0.318
M1-2 7 0.1 111 168 3 5 0.973 0.621 0.120 0.501 0.473 0.015 0.458
M1-2 7 0.2 84 114 5 7 0.952 0.660 0.079 0.581 0.615 0.009 0.607
M1-2 8 none 183 333 0 1 0.995 0.577 0.212 0.365 0.378 0.033 0.345
M1-2 8 0.1 120 194 3 5 0.983 0.673 0.135 0.538 0.521 0.020 0.502
M1-2 8 0.2 84 114 5 7 0.952 0.688 0.082 0.606 0.606 0.009 0.597
M2-1 3 none 75 51 0 1 0.947 0.448 0.077 0.370 0.320 0.004 0.316
M2-1 3 0.1 66 46 3 4 0.955 0.512 0.064 0.448 0.375 0.004 0.371
M2-1 3 0.2 55 35 5 7 0.909 0.578 0.056 0.522 0.418 0.004 0.415
M2-1 4 none 96 95 0 1 0.969 0.551 0.103 0.448 0.397 0.009 0.388
M2-1 4 0.1 84 85 3 4 0.988 0.567 0.084 0.484 0.420 0.008 0.412
M2-1 4 0.2 67 61 5 7 0.940 0.659 0.071 0.588 0.500 0.006 0.493
M2-1 5 none 118 158 0 1 0.983 0.541 0.131 0.410 0.385 0.015 0.370
M2-1 5 0.1 97 127 3 4 0.990 0.516 0.101 0.415 0.349 0.012 0.337
M2-1 5 0.2 78 96 5 7 0.949 0.612 0.084 0.527 0.431 0.010 0.421
M2-1 6 none 145 240 0 1 0.979 0.502 0.163 0.340 0.348 0.023 0.325
M2-1 6 0.1 114 190 3 4 0.991 0.510 0.119 0.391 0.318 0.018 0.301
M2-1 6 0.2 91 149 5 7 0.956 0.579 0.098 0.480 0.378 0.015 0.364
M2-1 7 none 169 331 0 1 0.994 0.498 0.196 0.302 0.336 0.033 0.303
M2-1 7 0.1 127 246 3 4 1.000 0.521 0.137 0.384 0.339 0.024 0.315
M2-1 7 0.2 101 195 5 7 0.960 0.569 0.112 0.458 0.381 0.020 0.361
M2-1 8 none 198 469 0 1 1.000 0.500 0.233 0.267 0.327 0.045 0.282
M2-1 8 0.1 145 336 3 4 1.000 0.569 0.155 0.414 0.374 0.032 0.342
M2-1 8 0.2 117 276 5 7 0.966 0.633 0.127 0.506 0.432 0.026 0.406
M3-1 3 none 70 41 0 1 0.914 0.404 0.087 0.317 0.292 0.005 0.287
M3-1 3 0.1 70 41 0 1 0.914 0.435 0.082 0.353 0.306 0.005 0.301
M3-1 3 0.2 66 38 0 1 0.894 0.482 0.075 0.406 0.322 0.005 0.317
M3-1 4 none 93 92 0 1 0.979 0.391 0.119 0.272 0.290 0.011 0.279
M3-1 4 0.1 93 92 0 1 0.979 0.426 0.111 0.316 0.301 0.011 0.290
M3-1 4 0.2 86 84 0 1 0.977 0.455 0.100 0.354 0.298 0.010 0.288
M3-1 5 none 115 161 0 1 0.983 0.497 0.151 0.345 0.339 0.019 0.320
M3-1 5 0.1 115 161 0 1 0.983 0.518 0.140 0.378 0.344 0.018 0.325
M3-1 5 0.2 104 145 0 1 0.981 0.535 0.125 0.410 0.356 0.017 0.340
M3-1 6 none 138 248 0 1 0.993 0.586 0.189 0.398 0.450 0.029 0.421
M3-1 6 0.1 137 246 0 1 0.993 0.616 0.173 0.444 0.457 0.029 0.428
M3-1 6 0.2 121 216 0 1 0.992 0.629 0.150 0.479 0.472 0.025 0.447
M3-1 7 none 158 342 0 1 0.987 0.636 0.225 0.411 0.516 0.042 0.474
M3-1 7 0.1 155 332 0 1 0.987 0.672 0.204 0.468 0.531 0.041 0.490
M3-1 7 0.2 135 289 0 1 0.993 0.673 0.171 0.502 0.539 0.034 0.505
M3-1 8 none 179 460 0 1 1.000 0.679 0.262 0.417 0.557 0.059 0.498
M3-1 8 0.1 173 441 0 1 0.994 0.703 0.235 0.467 0.560 0.057 0.504
M3-1 8 0.2 148 371 0 1 0.993 0.699 0.192 0.507 0.561 0.044 0.517"""
KSEL = pd.read_csv(StringIO(_KSEL), sep=r"\s+", dtype={"floor": str})

# ---------------------------------------------------------------- training (Table 12.1) and cost
TRAINING = pd.DataFrame(
    [
        ["Branch A", "M1-1", "20 / 20 / 20", "20 / 20 / 20", "3 of 3", 0.1831, 19.8, 166],
        ["Branch A", "M1-2", "20 / 20 / 20", "20 / 20 / 19", "3 of 3", 0.8585, 18.9, 149],
        ["Branch A", "M2-1", "19 / 20 / 20", "16 / 19 / 17", "2 of 3", 0.6019, 16.2, 149],
        ["Branch A", "M3-1", "7 / 6 / 9", "4 / 3 / 6", "0 of 3", 0.4424, -4.0, 62],
        ["Branch B", "M1-1", "60 / 54 / 60", "60 / 50 / 58", "2 of 3", 0.0161, 68.2, 227],
        ["Branch B", "M1-2", "60 / 60 / 60", "59 / 60 / 60", "3 of 3", 0.0199, 55.1, 185],
        ["Branch B", "M2-1", "60 / 41 / 29", "59 / 37 / 25", "1 of 3", 0.0154, 52.0, 146],
        ["Branch B", "M3-1", "60 / 60 / 60", "60 / 59 / 59", "3 of 3", 0.0140, 67.1, 223],
        ["GDN", "M1-1", "30 / 18 / 30", "20 / 3 / 16", "2 of 3", 0.1970, 11.6, 83],
        ["GDN", "M1-2", "30 / 29 / 27", "26 / 14 / 12", "1 of 3", 0.7113, 33.2, 89],
        ["GDN", "M2-1", "30 / 26 / 26", "30 / 11 / 11", "1 of 3", 0.4859, 35.2, 73],
        ["GDN", "M3-1", "19 / 22 / 16", "4 / 7 / 1", "0 of 3", 0.2917, 31.5, 67],
    ],
    columns=["Model", "Machine", "Epochs run (3 seeds)", "Best epoch (3 seeds)", "Cap hit",
             "Val. error at best", "Val. gain over naive/usual (%)", "Mean fit time (s)"],
)
COST = pd.DataFrame(
    [
        ["PCA", 0.04, 0, "closed form"],
        ["Isolation Forest", 0.40, 0, "scikit-learn"],
        ["GDN", 78, 3139, "CPU-scale network"],
        ["HLSAD", 145, 0, "one seed"],
        ["Branch A", 131, 5921, "up to 20 epochs"],
        ["Branch B", 195, 9570, "up to 60 epochs"],
        ["Fusion A+B", 326, 15491, "no training of its own; cost of both branches"],
    ],
    columns=["Model", "Fit time (s)", "Trainable params", "Note"],
)

# ---------------------------------------------------------------- narrative content
CLAIMS = [
    ("Branch A localizes faulty sensors better than GDN and PCA", "Supported",
     "35 paired events. Mean gain over GDN +0.145 (95% CI +0.080 to +0.215), over PCA +0.234."),
    ("Fusion keeps Branch A's localization quality", "Supported",
     "Holds on 3 of 4 machines. Per event, A vs Fusion is 5 better, 26 equal, 4 worse (p = 1.0)."),
    ("Combining relation-level and sensor-level scores helps detection", "Modest",
     "F1 holds on 3 of 4 machines with margins of +0.003 to +0.044 AUPRC; tie on M2-1."),
    ("The fused model is a better detector than GDN, PCA or Isolation Forest", "Not supported",
     "Mean AUPRC 0.289 against 0.408, 0.377 and 0.328. ROC-AUC only ties GDN (0.855 vs 0.854)."),
    ("Triangles (higher-order structure) make the model work", "Not supported",
     "F3 holds on 0 of 4 machines, F4 on 1 of 4. No-triangle and random-pair variants match or beat the full model."),
    ("The fused model is robust to degraded inputs", "Not supported",
     "Keeps 23-26% of its AUPRC under added noise. Branch B is the cause."),
]

CAVEATS = [
    "Only four machines and 35 graded events stand behind every conclusion (M3-1 contributes just 4).",
    "The step-20 statistics are post-hoc, uncorrected for ten simultaneous tests, and ignore that events are nested in machines.",
    "PCA and HLSAD have one seed each; the robustness study uses seed 0 only.",
    "Threshold-based F1 is unreliable: alert ratios at the validation-q0.99 rule range from 0.5% to 68% of test steps.",
    "Ground-truth labels and source code are not in the archive, so no metric was recomputed from score arrays.",
]

WEAKNESSES = pd.DataFrame(
    [
        ["Detection is not state of the art within the study",
         "Fusion AUPRC 0.289 against GDN 0.408, PCA 0.377, IF 0.328. Per-machine winners: GDN, IF, IF, PCA.",
         "No detection-superiority claim. The contribution is localization and complementarity."],
        ["Topological ingredient not validated",
         "F3 0 of 4, F4 1 of 4. No-triangle and random-pair fused AUPRC equal or higher.",
         "Do not claim triangles or true topology drive the gains."],
        ["Fragility to noise",
         "Branch B keeps 17-18% and Fusion 23-26% of AUPRC at noise 0.25 / 0.5.",
         "Unsafe on noisy telemetry without noise-aware training or gating Branch B."],
        ["Very small evaluation",
         "4 machines, 35 events (M3-1: 4), 5 events of 5 steps or fewer, 3 machine-wide events.",
         "Wide uncertainty; tests are post-hoc and uncorrected."],
        ["Single-seed baselines",
         "PCA and HLSAD one run each; robustness numbers seed 0 only.",
         "PCA is deterministic (fine). HLSAD and robustness lack variance estimates."],
        ["HLSAD below chance",
         "AUPRC 0.035 < 0.044 random; ROC-AUC 0.378 < 0.5.",
         "Probably an orientation or implementation bug. Not a meaningful baseline as it stands."],
        ["Threshold transfer",
         "Alert ratios from 0.5% to 68% at validation-q0.99.",
         "F1 and PA-F1 are uninformative. Use AUPRC, ROC-AUC and Hit@k."],
        ["Branch A not converged; failed on M3-1",
         "20-epoch cap reached on three machines; M3-1 validation gain is -4% vs naive.",
         "Under-training may depress detection. M3-1 behaviour needs explaining."],
        ["Ablation comparability",
         "Gain vs 'usual' and validation error use graph-specific baselines and targets.",
         "The reconstruction benefit of topology is directional, not exact."],
    ],
    columns=["Issue", "Evidence in the archive", "Consequence"],
)

NEXT_STEPS = [
    "Train Branch A beyond 20 epochs and Branch B beyond 60, and check whether AUPRC rises. Investigate why Branch A's M3-1 forecaster never improves yet localizes best there.",
    "Train Branch B with noise augmentation, or gate its fusion weight by an estimated noise level. Fusion robustness is limited entirely by Branch B.",
    "Test the topology claim where it has the best chance: machines or events with weak single-sensor signatures, more machines (SMD has 28), several rewiring draws per seed.",
    "Replace the validation-q0.99 rule with a calibration that survives distribution shift before reporting F1 at all. Report PA-F1 only beside plain F1.",
    "Re-run HLSAD with three seeds and check the sign convention of its score. Add multiplicity control (for example Holm) to the step-20 tests.",
]

ESTABLISHES = [
    "A sensor-level graph-recurrent model (Branch A) on a correlation complex localizes faulty sensors better than GDN and PCA, consistently across machines, seeds and events. The margin survives uncorrected tests.",
    "Score-level fusion of a relation-level and a sensor-level model raises AUPRC and ROC-AUC over either branch alone while keeping localization on 3 of 4 machines, at the price of robustness.",
    "The study design is careful: complex built on the fit split only, k chosen by a written rule with the rejected alternative (k = 8) recorded, criteria declared before test data were judged, oracle F1 quarantined, and the two ablations that could falsify the claim were run and their failures reported.",
]
