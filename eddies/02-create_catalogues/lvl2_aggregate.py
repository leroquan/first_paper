# %%
import argparse
import os
import pandas as pd
import numpy as np

def track_eddies_level2(
    level1_data: pd.DataFrame,
    dist_threshold: float,
    time_threshold: int,
):
    df = level1_data.sort_values("time_index")
    # Store positions rather than a full dataframe copy for every time step.
    groups = df.groupby("time_index", sort=False).indices
    ids = df["id"].to_numpy()
    x = df["xc_mean"].to_numpy()
    y = df["yc_mean"].to_numpy()
    rotation = df["rotation_direction"].to_numpy()
    dmin = df["depth_min_[m]"].to_numpy()
    dmax = df["depth_max_[m]"].to_numpy()
    next_ids = np.full(len(df), None, dtype=object)
    dist2_thr = dist_threshold ** 2

    for step, (t, positions) in enumerate(groups.items(), start=1):
        for dt in range(1, time_threshold + 1):
            candidates = groups.get(t + dt)
            if candidates is None:
                continue
            xn, yn = x[candidates], y[candidates]
            rn = rotation[candidates]
            dmin_n, dmax_n = dmin[candidates], dmax[candidates]
            for pos in positions:
                if next_ids[pos] is not None:
                    continue
                # Linear-size temporary arrays instead of pairwise matrices.
                dx = xn - x[pos]
                dy = yn - y[pos]
                valid = (
                    (dx * dx + dy * dy < dist2_thr)
                    & (dmin_n <= dmax[pos])
                    & (dmax_n >= dmin[pos])
                    & (rn == rotation[pos])
                )
                matches = np.flatnonzero(valid)
                if matches.size:
                    next_ids[pos] = ids[candidates[matches[0]]]
        print(f"Tracked time step {step}/{len(groups)} (time_index={t})", flush=True)

    df["id_next"] = next_ids
    return df


def build_trajectories(df: pd.DataFrame):
    next_map = (
        df[["id", "id_next"]]
        .dropna()
        .set_index("id")["id_next"]
        .to_dict()
    )

    pointed_to = set(next_map.values())
    starts = [i for i in next_map.keys() if i not in pointed_to]

    visited = set()

    for start in starts:
        traj = [start]
        current = start
        visited.add(start)

        while current in next_map:
            nxt = next_map[current]
            if nxt in visited:
                break
            traj.append(nxt)
            visited.add(nxt)
            current = nxt

        yield traj



def iter_level2_rows(level1_data: pd.DataFrame, trajectories):
    indexed = level1_data.set_index("id", drop=False)

    for i, traj in enumerate(trajectories):

        aggregated_data = (
            indexed.loc[traj]
            .sort_values("time_index")
        )

        lifespan = (
            aggregated_data["time_index"].iloc[-1]
            - aggregated_data["time_index"].iloc[0]
        )

        yield {
            "id": i,
            "id_lvl1": aggregated_data["id"].tolist(),
            "time_indices(t)": aggregated_data["time_index"].tolist(),
            "dates(t)": aggregated_data["date"].tolist(),
            "xc(t)": aggregated_data["xc_mean"].tolist(),
            "yc(t)": aggregated_data["yc_mean"].tolist(),
            "depth_min(t)_[m]": aggregated_data["depth_min_[m]"].tolist(),
            "depth_max(t)_[m]": aggregated_data["depth_max_[m]"].tolist(),
            "volume(t)_[m3]": aggregated_data["volume_[m3]"].tolist(),
            "rotation_direction": aggregated_data.iloc[0]["rotation_direction"],
            "kinetic_energy(t)_[MJ]":
                aggregated_data["kinetic_energy_eddy_[MJ]"].tolist(),
            "lifespan_[h]": lifespan,
        }



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lake_name", type=str)
    args = parser.parse_args()
    folder = os.path.join(
        f"/storage/alplakes_test/{args.lake_name}_100m_2025/outputs_swirl",
        "eddy_catalogues_final",
    )
    input_path = os.path.join(folder, "lvl1.csv")
    output_path = os.path.join(folder, "lvl2.csv")
    columns = [
        "id", "time_index", "date", "xc_mean", "yc_mean",
        "depth_min_[m]", "depth_max_[m]", "volume_[m3]",
        "rotation_direction", "kinetic_energy_eddy_[MJ]",
    ]
    print(f"Loading required columns from {input_path}", flush=True)
    level1_data = pd.read_csv(input_path, usecols=columns)
    level1_data["time_index"] = level1_data["time_index"].round(0).astype(int)
    tracked = track_eddies_level2(level1_data, dist_threshold=10, time_threshold=2)
    del level1_data

    # Keep the existing catalogue intact until the entire run succeeds.
    import csv
    temporary_path = output_path + ".tmp"
    with open(temporary_path, "w", newline="") as output:
        writer = None
        count = 0
        for row in iter_level2_rows(tracked, build_trajectories(tracked)):
            if writer is None:
                writer = csv.DictWriter(output, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            count += 1
            if count % 1000 == 0:
                output.flush()
                print(f"Wrote {count:,} trajectories", flush=True)
    os.replace(temporary_path, output_path)
    print(f"Saved {count:,} trajectories to {output_path}", flush=True)


if __name__ == "__main__":
    main()
