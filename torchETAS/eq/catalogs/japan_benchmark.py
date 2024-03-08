# %%
from pathlib import Path
from typing import Union

from eq.data import Catalog, InMemoryDataset, Sequence, default_catalogs_dir
import pandas as pd
from obspy.clients.fdsn import Client
from obspy import UTCDateTime
import utm
import numpy as np

import torch

# Known bugs:
# Sampling is finnicky is the sequences explode


class JapanBenchmark(Catalog):
    """Catalogs generated for ETAS benchmarks."""

    def __init__(
        self,
        root_dir: Union[str, Path] = default_catalogs_dir / "Japan_Benchmark",
        train_daterange: list[pd.Timestamp, pd.Timestamp] = [
            pd.Timestamp("1926-01-01"),
            pd.Timestamp("1995-01-01"),
        ],
        val_daterange: list[pd.Timestamp, pd.Timestamp] = [
            pd.Timestamp("1995-01-01"),
            pd.Timestamp("2000-01-01"),
        ],
        test_daterange: list[pd.Timestamp, pd.Timestamp] = [
            pd.Timestamp("2000-01-01"),
            pd.Timestamp("2010-01-01"),
        ],
        latitude_range=[36, 42],
        longitude_range=[141, 145],
        mag_completeness: float = 4.5,
        use_utm=False,
    ):
        metadata = {
            "name": "Japan_Benchmark",
            "mag_completeness": mag_completeness,
            "train_daterange": train_daterange,
            "val_daterange": val_daterange,
            "test_daterange": test_daterange,
            "latitude_range": latitude_range,
            "longitude_range": longitude_range,
            "utm":use_utm,
        }

        super().__init__(root_dir=root_dir, metadata=metadata)

        self.train = InMemoryDataset.load_from_disk(self.root_dir / "train.pt")
        self.val = InMemoryDataset.load_from_disk(self.root_dir / "val.pt")
        self.test = InMemoryDataset.load_from_disk(self.root_dir / "test.pt")

    @property
    def required_files(self):
        return ["train.pt", "val.pt", "test.pt", "metadata.pt"]

    def get_catalog_set(
        self,
        start_time: pd.Timestamp = None,
        end_time: pd.Timestamp = None,
        client=Client("ISC"),
    ) -> InMemoryDataset:
        obspy_catalog = client.get_events(
            starttime=UTCDateTime(start_time),
            endtime=UTCDateTime(end_time),
            minmagnitude=self.metadata["mag_completeness"],
            minlatitude=self.metadata["latitude_range"][0],
            maxlatitude=self.metadata["latitude_range"][1],
            minlongitude=self.metadata["longitude_range"][0],
            maxlongitude=self.metadata["longitude_range"][1],
        )
        
        df = self.obspy2pd(obspy_catalog)

        t_start = 0.0
        t_end = (end_time - start_time) / pd.Timedelta("1 day")

        df = df.sort_values("time", ascending=[True])
        df = df.loc[df.mag>self.metadata["mag_completeness"]]    # should this be greater or equal?

        arrival_times = ((df.time - start_time) / pd.Timedelta("1 day")).values
        inter_times = np.diff(arrival_times, prepend=[t_start], append=[t_end])
        mag = df.mag.values

        if self.metadata["utm"] is True:
            x, y = [
                torch.as_tensor(coordinates, dtype=torch.fault32) 
                for coordinates in utm.from_latlon(df.lat.values, df.lon.values)[:2]
            ]
        else: 
            x=torch.as_tensor(df.lon.values, dtype=torch.float32),
            y=torch.as_tensor(df.lat.values, dtype=torch.float32),

        return InMemoryDataset(
            sequences=[
                Sequence(
                    inter_times=torch.as_tensor(inter_times, dtype=torch.float32),
                    t_start=t_start,
                    mag=torch.as_tensor(mag, dtype=torch.float32),
                    x=x,
                    y=y,
                )
            ]
        )

    def generate_catalog(self):
        """
        Generate earthquake sequences from the Global ComCat catalog from ANSS.
        based on the metadata provided during object initialization, and save them to disk in
        three separate PyTorch datasets for training, validation, and testing. The generated
        earthquake sequences are used to train a deep learning model for earthquake forecasting.

        This catalog is assembled in a two step process, first we querry a glabal catalog of
        magnitude 6 or greater. Next, we querry data around these major earthquakes.

        Returns:
            None
        """

        set_names = ["train", "val", "test"]
        for i_set in set_names:
            dataset = self.get_catalog_set(*self.metadata[f"{i_set}_daterange"])
            dataset.save_to_disk((self.root_dir / f"{i_set}.pt"))

    @staticmethod
    def obspy2pd(cat):
        times = []
        lats = []
        lons = []
        deps = []
        magnitudes = []
        magnitudestype = []
        for event in cat:
            if len(event.origins) != 0 and len(event.magnitudes) != 0:
                times.append(event.origins[0].time.datetime)
                lats.append(event.origins[0].latitude)
                lons.append(event.origins[0].longitude)
                deps.append(event.origins[0].depth)
                magnitudes.append(event.magnitudes[0].mag)
                magnitudestype.append(event.magnitudes[0].magnitude_type)

        df = pd.DataFrame(
            {
                "time": times,
                "lat": lats,
                "lon": lons,
                "depth": deps,
                "mag": magnitudes,
                "type": magnitudestype,
            },
        )

        return df.sort_values(by=["time"])


# %%
if __name__ == "__main__":
    import os

    os.system(
        "rm -rf /home/gcl/RB/kdascher/Projects/MAG_RECAST/recast/data/Japan_Benchmark"
    )

    catalog = JapanBenchmark()


# %%
