# %%
import argparse

import pandas as pd
import numpy as np
import os
import glob

# %%

# %%

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lake_name", type=str)
    args = parser.parse_args()
    lake = args.lake_name

    folder_path = rf"/storage/alplakes_test/{lake}_100m_2025/outputs_swirl"
    input_folder = os.path.join(folder_path, "eddy_catalogues_final")

    output_folder = os.path.join(folder_path, "eddy_catalogues_final")
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, "lvl1.csv")

    # %%
    lvl0_csv_path = os.path.join(input_folder, "lvl0.csv")
    # Skip the large cell-membership strings and other unused columns.
    required_columns = [
        'id', 'time_index', 'depth_index', 'date', 'depth_[m]', 'xc', 'yc',
        'surface_area_[m2]', 'volume_slice_[m3]', 'rotation_direction',
        'kinetic_energy_eddy_[MJ]',
    ]
    print(f"Loading required columns from {lvl0_csv_path}", flush=True)
    df_lvl0 = pd.read_csv(lvl0_csv_path, usecols=required_columns)
    df_lvl0 = df_lvl0.set_index('id', drop=False)
    print(f"Loaded {len(df_lvl0):,} rows; dataframe uses "
          f"{df_lvl0.memory_usage(deep=True).sum() / 1024**3:.2f} GiB", flush=True)

    # %% [markdown]
    # # Create catalogue lvl1

    # %%
    # Function to identify the different depths of an eddy
    def identify_eddy(level0_data, idx_already_aggregated, id_eddy, dist_threshold, depth_threshold):
        mask = (
                (~level0_data['id'].isin(idx_already_aggregated)) &
                (level0_data['date'] == level0_data.at[id_eddy, 'date']) &
                (level0_data['rotation_direction'] == level0_data.at[id_eddy, 'rotation_direction']) &
                (np.sqrt((level0_data['xc'] - level0_data.at[id_eddy, 'xc'])**2 + (level0_data['yc'] - level0_data.at[id_eddy, 'yc'])**2) < dist_threshold)
            )

        filtered_eddies = level0_data.loc[mask]
        sorted_by_depth = filtered_eddies.sort_values('depth_[m]', ascending=False).reset_index(drop=True)

        for i in range(1,len(sorted_by_depth)):
            if sorted_by_depth.iloc[i]['depth_index'] - sorted_by_depth.iloc[i-1]['depth_index']> depth_threshold:
                drop_idxs = sorted_by_depth.index[i:]
                sorted_by_depth = sorted_by_depth.drop(index=drop_idxs)
                break

        return sorted_by_depth

    # %%
    def aggregate_over_depth(df_lvl0):
        # Parameters
        dist_threshold = 5  # in number of cells
        depth_threshold = 5 # in number of cells
        eddy_rows_lvl1 = []  # Collect aggregated rows here
        id_level1 = 0
        idx_already_aggregated = set()

        # Main loop
        for idx in df_lvl0['id']:
            if idx in idx_already_aggregated:
                continue

            aggregated_data = identify_eddy(df_lvl0, idx_already_aggregated, idx, dist_threshold, depth_threshold)

            row = {
                'id': id_level1,
                'id_lvl0': aggregated_data['id'].tolist(),
                'time_index': aggregated_data.at[0, 'time_index'],
                'date': aggregated_data.at[0, 'date'],
                'depth_min_[m]': aggregated_data['depth_[m]'].min(),
                'depth_max_[m]': aggregated_data['depth_[m]'].max(),
                'xc_mean': aggregated_data['xc'].mean(),
                'yc_mean': aggregated_data['yc'].mean(),
                'surface_area_mean_[m2]': aggregated_data['surface_area_[m2]'].mean(),
                'volume_[m3]': aggregated_data['volume_slice_[m3]'].sum(),
                'rotation_direction': aggregated_data.at[0, 'rotation_direction'],
                'kinetic_energy_eddy_[MJ]': aggregated_data['kinetic_energy_eddy_[MJ]'].sum()
            }

            eddy_rows_lvl1.append(row)
            idx_already_aggregated.update(aggregated_data['id'].tolist())
            id_level1 += 1

        return eddy_rows_lvl1

    # Process and save one time step at a time, without worker copies.
    # Replace the catalogue only after the whole run succeeds.
    temporary_path = output_path + ".tmp"
    next_id = 0
    time_indices = np.unique(df_lvl0['time_index'])
    with open(temporary_path, 'w', newline='') as output:
        for step, idx_time in enumerate(time_indices, start=1):
            rows = aggregate_over_depth(df_lvl0.loc[df_lvl0['time_index'] == idx_time])
            for row in rows:
                row['id'] = next_id
                next_id += 1
            pd.DataFrame(rows).to_csv(output, index=False, header=(step == 1))
            output.flush()
            print(f"Completed time step {step}/{len(time_indices)} "
                  f"(time_index={idx_time}); {next_id:,} eddies written", flush=True)
            del rows
    os.replace(temporary_path, output_path)
    print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
