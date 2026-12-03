import logging
import os
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import netCDF4 as nc
import numpy as np

from smrf.utils.spatialnc import add_proj, add_proj_from_file
from smrf.version import __version__ as SMRF_VERSION

# Topo is only used for type hints. Importing it at runtime creates a circular
# import, because load_topo uses the compression settings of this module.
if TYPE_CHECKING:
    from smrf.data.load_topo import Topo


class OutputNetcdf:
    """
    Class to write output data to NetCDF files.
    """

    type = "netcdf"
    FILE_EXTENSION = ".nc"
    fmt = "%Y-%m-%d %H:%M:%S"
    COMPRESSION = MappingProxyType(
        {
            "compression": "blosc_zstd",
            "blosc_shuffle": 1,
            "complevel": 5,
        }
    )
    COORD_COMPRESSION = MappingProxyType({"compression": "zlib", "complevel": 4})
    # Environment variable that sets the number of threads for blosc compression
    BLOSC_THREADS_ENV = "BLOSC_NTHREADS"
    DIMENSIONS = ("time", "y", "x")
    LEAST_SIGNIFICANT_DIGITS = 4

    def __init__(
        self, output_variables: dict, topo: "Topo", time: dict, out_config: dict
    ):
        """
        Initialize the OutputNetcdf() class

        Args:
            output_variables: Dict of output variable name (key)
                              and the module (value) creating it
            topo:             Topo instance
            time:             Time configuration
            out_config:       Configuration from [output] section
        """

        self._logger = logging.getLogger(__name__)

        self.output_variables = output_variables
        self.topo = topo
        self.out_config = out_config
        self.out_location = out_config["out_location"]

        self.run_time_step = int(time["time_step"])
        self.out_frequency = int(out_config["frequency"])
        self.create_time = datetime.now().strftime(self.fmt)

        # Retrieve projection information from topo
        self.map_meta = add_proj_from_file(topo.file)

        # Keep the files open for the whole run instead of opening them at every time step
        self.datasets = {}
        for nc_variable, module in self.output_variables.items():
            file_name = self.file_name(nc_variable)

            if os.path.isfile(file_name):
                self.datasets[nc_variable] = self.append_to_existing_file(file_name)
            else:
                self.datasets[nc_variable] = self.create_new_file(
                    file_name, nc_variable, module, time
                )

        self._last_date_time = None

    @classmethod
    def set_compression_threads(cls, threads: int) -> None:
        """
        Set the number of threads blosc uses to compress NetCDF files.

        :param threads: Number of threads
        """
        os.environ[cls.BLOSC_THREADS_ENV] = str(threads)

    @property
    def out_location(self):
        return self._out_location

    @out_location.setter
    def out_location(self, path: str):
        self._out_location = Path(path)

    @property
    def topo_x(self):
        return self.topo.x

    @property
    def topo_y(self):
        return self.topo.y

    def file_name(self, file_name: str) -> str:
        """
        Construct a file name based on the module OUTPUT_VARIABLES information. The
        key is the file name and the primary variable.

        :param file_name: File name to use

        :return: str - file name
        """
        return self.out_location.joinpath(file_name + self.FILE_EXTENSION).as_posix()

    def append_to_existing_file(self, file_name: str) -> nc.Dataset:
        """
        Open an existing netCDF to add or update data

        :param file_name: Absolute path to the file location

        :return: nc.Dataset - file opened in append mode
        """
        self._logger.warning(f"Opening {file_name}, data may be overwritten!")

        # open in append mode
        file = nc.Dataset(file_name, "a")
        file.last_modified = f"[{self.create_time}] Data added or updated"

        if "projection" not in file.variables:
            file = add_proj(file, map_meta=self.map_meta)

        file.setncattr_string("SMRF_version", SMRF_VERSION)

        return file

    def create_new_file(
        self, file_name: str, nc_variable: str, module, time: dict
    ) -> nc.Dataset:
        """
        Create a new netCDF that will be written to by the module

        :param file_name:   Absolute path to the file location
        :param nc_variable: Variable name of the NetCDF
        :param module:      ::module:smrf.distribute: Instance that produced the output data
        :param time:        Current time when file was created

        :return: nc.Dataset - new file, open for writing
        """
        self._logger.debug(f"Creating {file_name}")

        new_file = nc.Dataset(file_name, "w", format="NETCDF4", clobber=True)

        # Dimensions
        new_file.createDimension(self.DIMENSIONS[0], None)
        new_file.createDimension(self.DIMENSIONS[1], self.topo_y.shape[0])
        new_file.createDimension(self.DIMENSIONS[2], self.topo_x.shape[0])

        # Variables
        time_var = new_file.createVariable(
            "time", "f4", (self.DIMENSIONS[0]), **self.COORD_COMPRESSION
        )  # type: ignore
        y_var = new_file.createVariable(
            "y", "f", self.DIMENSIONS[1], **self.COORD_COMPRESSION
        )  # type: ignore
        x_var = new_file.createVariable(
            "x", "f", self.DIMENSIONS[2], **self.COORD_COMPRESSION
        )  # type: ignore
        variable = new_file.createVariable(
            nc_variable,
            self.out_config["netcdf_output_precision"],
            self.DIMENSIONS,
            # One chunk per time step over the whole grid
            chunksizes=(1, self.topo_y.shape[0], self.topo_x.shape[0]),
            least_significant_digit=self.LEAST_SIGNIFICANT_DIGITS,
            **self.COMPRESSION,
        )  # type: ignore

        # Attributes
        time_var.units = "hours since {}".format(time["start_date"])
        time_var.calendar = "standard"
        time_var.time_zone = time["time_zone"]
        time_var.long_name = "time"

        y_var.units = "meters"
        y_var.description = "UTM, north south"
        y_var.long_name = "y coordinate"

        x_var.units = "meters"
        x_var.description = "UTM, east west"
        x_var.long_name = "x coordinate"

        variable.module = str(module)
        variable.units = module.OUTPUT_VARIABLES[nc_variable]["units"]
        variable.long_name = module.OUTPUT_VARIABLES[nc_variable]["long_name"]

        # Global attribute
        new_file.setncattr_string("Conventions", "CF-1.6")
        new_file.setncattr_string("dateCreated", self.create_time)
        new_file.setncattr_string(
            "title",
            "Distributed {} data from SMRF".format(
                module.OUTPUT_VARIABLES[nc_variable]["long_name"]
            ),
        )
        new_file.setncattr_string(
            "history", f"[{self.create_time}] Create netCDF4 file"
        )
        new_file = add_proj(new_file, map_meta=self.map_meta)

        new_file.variables["y"][:] = self.topo_y
        new_file.variables["x"][:] = self.topo_x

        new_file.setncattr_string("SMRF_version", SMRF_VERSION)

        return new_file

    def output(self, date_time: datetime) -> None:
        """
        Output a time step

        Args:
            date_time: the date time object for the time step to be saved
        """
        # The previous day is complete, write it to disk
        if (
            self._last_date_time is not None
            and date_time.date() != self._last_date_time.date()
        ):
            self.sync()

        for nc_variable, module in self.output_variables.items():
            # Get the data from the distribution class
            data = getattr(module, nc_variable)
            self._logger.debug(
                f"{date_time} Writing variable {nc_variable} to from module {module!s} netCDF"
            )

            if data is None:
                data = np.zeros((self.topo.ny, self.topo.nx))

            dataset = self.datasets[nc_variable]

            # the current time integer
            times = dataset.variables["time"]
            t = nc.date2num(date_time.replace(tzinfo=None), times.units, times.calendar)

            existing_times = np.where(times[:] == t)[0]
            if existing_times.size > 0:
                index = existing_times[0]
            else:
                index = len(times)

            # insert the time and data
            dataset.variables["time"][index] = t

            if self.out_config["mask_output"]:
                data = data * self.topo.mask

            dataset.variables[nc_variable][index, :] = data

        self._last_date_time = date_time

    def sync(self) -> None:
        """
        Write all data of the open output files to disk
        """
        for dataset in self.datasets.values():
            dataset.sync()

    def close(self) -> None:
        """
        Close all output files
        """
        for dataset in self.datasets.values():
            dataset.close()
