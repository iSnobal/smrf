import os
from unittest import mock

import netCDF4 as nc
import numpy as np
import numpy.testing as npt
import pandas as pd

from smrf.distribute import AirTemperature, CloudFactor
from smrf.framework.model_framework import SMRF
from smrf.output.output_netcdf import OutputNetcdf
from smrf.tests.smrf_test_case import SMRFTestCase
from smrf.tests.tolerances import GOLD_RTOL
from smrf.version import __version__ as SMRF_VERSION


class TestOutputNetCDF(SMRFTestCase):
    def setUp(self):
        self.smrf = SMRF(self.base_config_copy())
        self.smrf.load_topo()
        module = AirTemperature()

        self.variable_dict = {"air_temp": module}

        self.writer = OutputNetcdf(
            self.variable_dict,
            self.smrf.topo,
            self.smrf.config["time"],
            self.smrf.config["output"],
        )
        # Start each test with a new file, since the output folder is shared
        self.addCleanup(os.remove, self.writer.file_name("air_temp"))
        self.addCleanup(self.close_writer)

    def close_writer(self) -> None:
        """
        Close the output files, unless the test closed them already.
        """
        for dataset in self.writer.datasets.values():
            if dataset.isopen():
                dataset.close()

    def read_air_temp(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Times and values in the air_temp output file.
        """
        with nc.Dataset(self.writer.file_name("air_temp")) as out_file:
            return out_file.variables["time"][:], out_file.variables["air_temp"][:]

    def test_property_output_variables(self):
        self.assertEqual(self.variable_dict, self.writer.output_variables)

    def test_property_out_config(self):
        self.assertEqual(self.smrf.config["output"], self.writer.out_config)

    def test_property_topo_x_y(self):
        npt.assert_equal(self.smrf.topo.x, self.writer.topo_x)
        npt.assert_equal(self.smrf.topo.y, self.writer.topo_y)

    def test_netcdf_smrf_version(self):
        self.writer.close()

        with nc.Dataset(self.writer.file_name("air_temp")) as out_file:
            self.assertEqual(SMRF_VERSION, out_file.getncattr("SMRF_version"))
            self.assertTrue(out_file.variables["air_temp"].dtype == np.float32)

    def test_netcdf_chunks(self):
        self.writer.close()

        with nc.Dataset(self.writer.file_name("air_temp")) as out_file:
            self.assertEqual(
                [1, self.smrf.topo.ny, self.smrf.topo.nx],
                out_file.variables["air_temp"].chunking(),
            )

    def test_netcdf_compression(self):
        self.writer.close()

        with nc.Dataset(self.writer.file_name("air_temp")) as out_file:
            filters = out_file.variables["air_temp"].filters()
            self.assertEqual(
                {"compressor": "blosc_zstd", "shuffle": 1}, filters["blosc"]
            )
            self.assertEqual(5, filters["complevel"])

    def test_set_compression_threads(self):
        with mock.patch.dict(os.environ):
            OutputNetcdf.set_compression_threads(4)

            self.assertEqual("4", os.environ[OutputNetcdf.BLOSC_THREADS_ENV])

    def test_netcdf_precision(self):
        self.writer.out_config["netcdf_output_precision"] = "double"

        writer = OutputNetcdf(
            {
                "cloud_factor": CloudFactor(
                    {
                        "time": {
                            "time_zone": "utc",
                            "start_date": "2025-10-01 00:00",
                        },
                    }
                )
            },
            self.smrf.topo,
            self.smrf.config["time"],
            self.smrf.config["output"],
        )
        writer.close()

        with nc.Dataset(writer.file_name("cloud_factor")) as out_file:
            self.assertTrue(out_file.variables["cloud_factor"].dtype == np.float64)

    def test_output(self):
        array = np.full((self.smrf.topo.ny, self.smrf.topo.nx), 5.0)
        self.variable_dict["air_temp"].air_temp = array
        self.writer.output(self.smrf.date_time[0])
        self.writer.close()

        file_times, data = self.read_air_temp()
        npt.assert_equal(file_times, [0])
        npt.assert_allclose(data, [array], atol=GOLD_RTOL)

    def test_output_existing_file(self):
        self.writer.output(self.smrf.date_time[0])
        self.writer.close()

        # The file exists now and is opened in append mode
        self.writer = OutputNetcdf(
            self.variable_dict,
            self.smrf.topo,
            self.smrf.config["time"],
            self.smrf.config["output"],
        )
        self.writer.output(self.smrf.date_time[1])
        self.writer.close()

        file_times, _ = self.read_air_temp()
        npt.assert_equal(file_times, [0, 1])

    def test_output_overwrite(self):
        shape = (self.smrf.topo.ny, self.smrf.topo.nx)
        module = self.variable_dict["air_temp"]
        module.air_temp = np.full(shape, 5.0)
        self.writer.output(self.smrf.date_time[0])
        self.writer.output(self.smrf.date_time[1])
        module.air_temp = np.full(shape, 6.0)
        self.writer.output(self.smrf.date_time[0])
        self.writer.close()

        # The first time step is overwritten, the second is kept
        file_times, data = self.read_air_temp()
        npt.assert_equal(file_times, [0, 1])
        npt.assert_allclose(
            data, [np.full(shape, 6.0), np.full(shape, 5.0)], atol=GOLD_RTOL
        )

    def test_output_none(self):
        self.writer.output(self.smrf.date_time[0])
        self.writer.close()

        _, data = self.read_air_temp()
        npt.assert_equal(data, np.zeros((1, self.smrf.topo.ny, self.smrf.topo.nx)))

    def test_output_mask(self):
        self.writer.out_config["mask_output"] = True
        array = np.full((self.smrf.topo.ny, self.smrf.topo.nx), 5.0)
        self.variable_dict["air_temp"].air_temp = array
        self.writer.output(self.smrf.date_time[0])
        self.writer.close()

        _, data = self.read_air_temp()
        npt.assert_allclose(data, [array * self.smrf.topo.mask], atol=GOLD_RTOL)

    def test_output_sync_on_new_date(self):
        start = self.smrf.date_time[0]

        with mock.patch.object(self.writer, "sync") as sync:
            self.writer.output(start)
            self.writer.output(start + pd.Timedelta(hours=1))
            sync.assert_not_called()

            self.writer.output(start + pd.Timedelta(days=1))
            sync.assert_called_once()

    def test_close(self):
        self.writer.close()

        for dataset in self.writer.datasets.values():
            self.assertFalse(dataset.isopen())
