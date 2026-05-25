from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StageSpec:
    stage: str
    attrs: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run weighted extensions for all four analysis approaches.")
    parser.add_argument("--n-sims", type=int, default=30, help="Permutation/null simulations for weighted null comparisons.")
    parser.add_argument("--seed", type=int, default=20260408, help="Random seed.")
    parser.add_argument("--tag", type=str, default="analysis2_weighted", help="Output file tag.")
    return parser.parse_args()


def gini_coefficient(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return np.nan
    if np.all(arr == 0):
        return 0.0
    arr = np.sort(np.clip(arr, 0, None))
    n = arr.size
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * arr) / (n * np.sum(arr))) - (n + 1) / n)


def one_sided_mc_pvalue(null_values: np.ndarray, observed: float) -> float:
    if null_values.size == 0:
        return np.nan
    exceed = int(np.sum(null_values >= observed))
    return float((1 + exceed) / (null_values.size + 1))


def load_year_baci(data_dir: Path, year: int) -> pd.DataFrame:
    path = data_dir / f"BACI_HS92_Y{int(year)}_V202601.csv"
    if not path.exists():
        return pd.DataFrame(columns=["i", "j", "k", "v"])
    df = pd.read_csv(path, usecols=["i", "j", "k", "v"])
    df = df.rename(columns={"i": "exporter", "j": "importer", "k": "hs6", "v": "trade_value"})
    df["trade_value"] = pd.to_numeric(df["trade_value"], errors="coerce").fillna(0.0)
    df = df.loc[(df["trade_value"] > 0) & (df["exporter"] != df["importer"])].copy()
    return df


def undirected_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["u", "v", "weight"])
    a = np.minimum(df["exporter"].to_numpy(), df["importer"].to_numpy())
    b = np.maximum(df["exporter"].to_numpy(), df["importer"].to_numpy())
    out = pd.DataFrame({"u": a, "v": b, "weight": df["trade_value"].to_numpy(dtype=float)})
    out = out.groupby(["u", "v"], as_index=False)["weight"].sum()
    return out


def build_weighted_graph(edges: pd.DataFrame) -> nx.Graph:
    g = nx.Graph()
    if not edges.empty:
        g.add_weighted_edges_from(edges[["u", "v", "weight"]].itertuples(index=False, name=None))
    return g


def weighted_reciprocity(df_directed: pd.DataFrame) -> float:
    if df_directed.empty:
        return np.nan
    grouped = (
        df_directed.groupby(["exporter", "importer"], as_index=False)["trade_value"]
        .sum()
        .rename(columns={"trade_value": "w"})
    )
    rev = grouped.rename(columns={"exporter": "importer", "importer": "exporter", "w": "w_rev"})
    merged = grouped.merge(rev, on=["exporter", "importer"], how="left")
    merged["w_rev"] = merged["w_rev"].fillna(0.0)
    total = float(merged["w"].sum())
    if total <= 0:
        return np.nan
    num = float(np.minimum(merged["w"].to_numpy(), merged["w_rev"].to_numpy()).sum())
    return float(num / total)


def hs2_to_sector(hs6_value: object) -> str:
    s = str(hs6_value)
    if len(s) < 2:
        return "Other"
    try:
        hs2 = int(s[:2])
    except Exception:
        return "Other"

    if 1 <= hs2 <= 24:
        return "Agriculture"
    if 25 <= hs2 <= 27:
        return "Minerals_Energy"
    if 28 <= hs2 <= 38:
        return "Chemicals"
    if 50 <= hs2 <= 63:
        return "Textiles"
    if 84 <= hs2 <= 85:
        return "Machinery_Electronics"
    if 86 <= hs2 <= 89:
        return "Transport"
    if 39 <= hs2 <= 49 or 64 <= hs2 <= 83 or 90 <= hs2 <= 99:
        return "Other_Manufacturing"
    return "Other"


def approach1_weighted_baseline(data_dir: Path, years: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for year in years:
        year_df = load_year_baci(data_dir, year)
        edges = undirected_aggregate(year_df)
        g = build_weighted_graph(edges)

        strengths = np.array([d for _, d in g.degree(weight="weight")], dtype=float)
        rows.append(
            {
                "year": int(year),
                "n_nodes": int(g.number_of_nodes()),
                "n_edges": int(g.number_of_edges()),
                "total_weight": float(edges["weight"].sum()) if not edges.empty else 0.0,
                "weighted_avg_clustering": float(nx.average_clustering(g, weight="weight")) if g.number_of_nodes() > 2 else np.nan,
                "strength_gini": gini_coefficient(strengths),
            }
        )
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def approach2_weighted_homophily(data_dir: Path, years: list[int], controls_file: Path, n_sims: int, seed: int) -> pd.DataFrame:
    controls = pd.read_csv(controls_file)
    controls["country_code"] = pd.to_numeric(controls["country_code"], errors="coerce")
    controls["year"] = pd.to_numeric(controls["year"], errors="coerce")
    controls = controls.dropna(subset=["country_code", "year"]).copy()
    controls["country_code"] = controls["country_code"].astype(int)
    controls["year"] = controls["year"].astype(int)

    stages = [
        StageSpec("stage1_continent", ("continent",)),
        StageSpec("stage2_continent_income", ("continent", "income_group")),
        StageSpec("stage3_continent_income_subregion", ("continent", "income_group", "subregion")),
        StageSpec("stage4_plus_wto", ("continent", "income_group", "subregion", "wto_member")),
    ]

    rng_master = np.random.default_rng(seed)
    rows: list[dict] = []

    for year in years:
        year_df = load_year_baci(data_dir, year)
        edges = undirected_aggregate(year_df)
        if edges.empty:
            continue

        total_w = float(edges["weight"].sum())
        if total_w <= 0:
            continue

        year_controls = controls.loc[controls["year"] == int(year)].copy()

        for st in stages:
            cols = ["country_code", *st.attrs]
            if not set(cols).issubset(year_controls.columns):
                continue

            yc = year_controls[cols].drop_duplicates(subset=["country_code"], keep="first").copy()
            for c in st.attrs:
                yc[c] = yc[c].fillna("UNKNOWN").astype(str)
            if len(st.attrs) == 1:
                yc["group"] = yc[st.attrs[0]]
            else:
                yc["group"] = yc[list(st.attrs)].agg("|".join, axis=1)

            group_map = dict(zip(yc["country_code"].astype(int), yc["group"].astype(str)))

            obs = edges.copy()
            obs["g_u"] = obs["u"].map(group_map).fillna("UNKNOWN")
            obs["g_v"] = obs["v"].map(group_map).fillna("UNKNOWN")
            obs_same = obs.loc[obs["g_u"] == obs["g_v"], "weight"].sum()
            obs_share = float(obs_same / total_w)

            nodes = sorted(set(obs["u"]).union(set(obs["v"])))
            node_to_group = np.array([group_map.get(int(n), "UNKNOWN") for n in nodes], dtype=object)
            node_index = {n: i for i, n in enumerate(nodes)}
            u_idx = obs["u"].map(node_index).to_numpy(dtype=int)
            v_idx = obs["v"].map(node_index).to_numpy(dtype=int)
            w = obs["weight"].to_numpy(dtype=float)

            null_vals = []
            for _ in range(int(n_sims)):
                perm = rng_master.permutation(node_to_group)
                same = perm[u_idx] == perm[v_idx]
                share = float(w[same].sum() / total_w)
                null_vals.append(share)

            null_arr = np.array(null_vals, dtype=float)
            rows.append(
                {
                    "year": int(year),
                    "stage": st.stage,
                    "attributes": "|".join(st.attrs),
                    "observed_within_group_weight_share": obs_share,
                    "null_mean_within_group_weight_share": float(np.mean(null_arr)) if null_arr.size else np.nan,
                    "null_std_within_group_weight_share": float(np.std(null_arr, ddof=0)) if null_arr.size else np.nan,
                    "within_group_weight_share_gap": obs_share - (float(np.mean(null_arr)) if null_arr.size else np.nan),
                    "p_value_one_sided": one_sided_mc_pvalue(null_arr, obs_share),
                    "n_simulations": int(n_sims),
                }
            )

    return pd.DataFrame(rows).sort_values(["year", "stage"]).reset_index(drop=True)


def approach3_weighted_sectoral(data_dir: Path, years: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for year in years:
        year_df = load_year_baci(data_dir, year)
        if year_df.empty:
            continue
        year_df = year_df.copy()
        year_df["sector"] = year_df["hs6"].map(hs2_to_sector)

        for sector, part in year_df.groupby("sector"):
            edges = undirected_aggregate(part)
            g = build_weighted_graph(edges)
            strengths = np.array([d for _, d in g.degree(weight="weight")], dtype=float)
            rows.append(
                {
                    "year": int(year),
                    "sector": str(sector),
                    "n_nodes": int(g.number_of_nodes()),
                    "n_edges": int(g.number_of_edges()),
                    "total_weight": float(edges["weight"].sum()) if not edges.empty else 0.0,
                    "weighted_avg_clustering": float(nx.average_clustering(g, weight="weight")) if g.number_of_nodes() > 2 else np.nan,
                    "strength_gini": gini_coefficient(strengths),
                }
            )

    return pd.DataFrame(rows).sort_values(["year", "sector"]).reset_index(drop=True)


def approach4_weighted_directed(data_dir: Path, years: list[int], n_sims: int, seed: int) -> pd.DataFrame:
    rng_master = np.random.default_rng(seed + 17)
    rows: list[dict] = []

    for year in years:
        year_df = load_year_baci(data_dir, year)
        if year_df.empty:
            continue

        directed = (
            year_df.groupby(["exporter", "importer"], as_index=False)["trade_value"]
            .sum()
            .rename(columns={"trade_value": "weight"})
        )

        obs_recip = weighted_reciprocity(year_df)

        und = undirected_aggregate(year_df)
        g_und = build_weighted_graph(und)
        obs_wclust = float(nx.average_clustering(g_und, weight="weight")) if g_und.number_of_nodes() > 2 else np.nan

        w = directed["weight"].to_numpy(dtype=float)
        null_recip = []
        null_wclust = []

        base_pairs = directed[["exporter", "importer"]].copy()
        for _ in range(int(n_sims)):
            perm_w = rng_master.permutation(w)
            sim_dir = base_pairs.copy()
            sim_dir["weight"] = perm_w

            sim_df = sim_dir.rename(columns={"weight": "trade_value"})
            null_recip.append(weighted_reciprocity(sim_df))

            sim_und = sim_dir.copy()
            a = np.minimum(sim_und["exporter"].to_numpy(), sim_und["importer"].to_numpy())
            b = np.maximum(sim_und["exporter"].to_numpy(), sim_und["importer"].to_numpy())
            sim_und2 = pd.DataFrame({"u": a, "v": b, "weight": sim_und["weight"].to_numpy(dtype=float)})
            sim_und2 = sim_und2.groupby(["u", "v"], as_index=False)["weight"].sum()
            sim_g = build_weighted_graph(sim_und2)
            sim_wc = float(nx.average_clustering(sim_g, weight="weight")) if sim_g.number_of_nodes() > 2 else np.nan
            null_wclust.append(sim_wc)

        null_recip_arr = np.array(null_recip, dtype=float)
        null_wclust_arr = np.array(null_wclust, dtype=float)

        rows.append(
            {
                "year": int(year),
                "weighted_reciprocity": float(obs_recip),
                "null_mean_weighted_reciprocity": float(np.nanmean(null_recip_arr)),
                "weighted_reciprocity_gap": float(obs_recip - np.nanmean(null_recip_arr)),
                "p_weighted_reciprocity_one_sided": one_sided_mc_pvalue(null_recip_arr[~np.isnan(null_recip_arr)], float(obs_recip)),
                "weighted_avg_clustering_undirected": float(obs_wclust),
                "null_mean_weighted_avg_clustering_undirected": float(np.nanmean(null_wclust_arr)),
                "weighted_clustering_gap": float(obs_wclust - np.nanmean(null_wclust_arr)),
                "p_weighted_clustering_one_sided": one_sided_mc_pvalue(null_wclust_arr[~np.isnan(null_wclust_arr)], float(obs_wclust)),
                "n_simulations": int(n_sims),
            }
        )

    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parent
    data_dir = project_root.parent / "BACI_datasets"
    results_dir = project_root / "outputs" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    years = list(range(1995, 2025))

    out1 = results_dir / f"weighted_approach1_baseline_{args.tag}.csv"
    out2 = results_dir / f"weighted_approach2_homophily_progression_{args.tag}.csv"
    out3 = results_dir / f"weighted_approach3_sectoral_{args.tag}.csv"
    out4 = results_dir / f"weighted_approach4_directed_{args.tag}.csv"

    df1 = approach1_weighted_baseline(data_dir=data_dir, years=years)
    df1.to_csv(out1, index=False)

    controls_file = project_root.parent / "country_controls_by_year.csv"
    if controls_file.exists():
        df2 = approach2_weighted_homophily(
            data_dir=data_dir,
            years=years,
            controls_file=controls_file,
            n_sims=int(args.n_sims),
            seed=int(args.seed),
        )
        df2.to_csv(out2, index=False)
    else:
        print(f"Skipping approach 2 weighted homophily (missing controls file: {controls_file})")

    df3 = approach3_weighted_sectoral(data_dir=data_dir, years=years)
    df3.to_csv(out3, index=False)

    df4 = approach4_weighted_directed(
        data_dir=data_dir,
        years=years,
        n_sims=int(args.n_sims),
        seed=int(args.seed),
    )
    df4.to_csv(out4, index=False)

    print(f"Saved: {out1}")
    if out2.exists():
        print(f"Saved: {out2}")
    print(f"Saved: {out3}")
    print(f"Saved: {out4}")


if __name__ == "__main__":
    main()
