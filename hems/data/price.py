import pandas as pd

from .abstract import DataLoader


class PriceLoader(DataLoader):
    def load(self):
        self.data = pd.read_csv(
            self.file_path,
            sep=";",
            decimal=",",
            index_col=0,
            parse_dates=True,
            date_format="%d/%m/%Y %H:%M:%S",
        )

    def process(self):
        super().process()
        self.data = self.data.sort_index()
        self.data = self.data.rename(columns={"Euro": "price"})
        self.data = self.data[~self.data.index.duplicated(keep="first")]
