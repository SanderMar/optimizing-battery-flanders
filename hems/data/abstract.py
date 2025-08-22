from abc import ABC, abstractmethod
from datetime import datetime

from pandas import DataFrame


class DataLoader(ABC):
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.data = None
        self.processed = False

    def load_processed(self):
        """
        Load the data and process it to the expected format.
        """
        self.load()
        self.process()

    @abstractmethod
    def load(self):
        """Load the data from the given file."""
        self.data = DataFrame()

    @abstractmethod
    def process(self):
        """Process the data to the expected format. Data must be loaded first."""
        if self.data is None:
            raise ValueError("Data not loaded. Call load() before process().")
        self.processed = True

    def get_data(
        self, start_date: datetime | None = None, end_date: datetime | None = None
    ) -> DataFrame:
        """
        Return the data in the expected format for the given date range.
        Start is inclusive and end is exclusive.
        If no range is given, the entire data is returned. If data is not
        processed, the raw data is returned disregarding the date range.
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load() before get_data().")
        if not self.processed:
            return self.data

        data = self.data
        if start_date is not None:
            data = data[data.index >= start_date]
        if end_date is not None:
            data = data[data.index < end_date]
        return data  # type: ignore

    def get_months(self, months: list[int], year: int | None = None) -> DataFrame:
        if self.data is None:
            raise ValueError("Data not loaded. Call load() before get_months().")

        data = self.data
        if year is not None:
            data: DataFrame = data[data.index.year == year]  # type: ignore

        data = data[data.index.month.isin(months)]  # type: ignore
        data = data.sort_index()
        return data
