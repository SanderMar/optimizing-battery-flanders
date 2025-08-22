import pandas as pd

from .abstract import DataLoader


class ElectricityLoader(DataLoader):
    FILE_NAME = "robin-data-01012024-28022025.csv"

    def load(self):
        self.data = pd.read_csv(
            self.file_path,
            sep=";",
            index_col="Bijgewerkte tijd",
            parse_dates=["Bijgewerkte tijd"],
        )

    def process(self):
        super().process()

        data = self.data.rename(
            columns={
                # These columns seem to be in W.
                "solar_production": "production",
                "total_power_usage": "demand",
            }
        )
        data = data[["demand", "production"]]
        self.data = data / 1000
        # NOTE: Data is in 5 minutes intervals. Resample to 15 minutes.
        #       Data is in kW, convert to kWh (* 0.25).
        self.data = self.data.resample("15min").mean() * 0.25
        self.data: pd.DataFrame = self.data.bfill()
        self.data = self.data.sort_index()
