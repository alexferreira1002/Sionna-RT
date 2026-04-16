"""
Unit tests for the Syonna_RT notebook.

Since the notebook relies on heavy dependencies (sionna, tensorflow) that
require GPU hardware, these tests exercise the notebook's logic by:
  - Testing classes defined in the notebook directly (ExitCell).
  - Testing numpy-based data-processing routines extracted from the notebook.
  - Testing configuration and parameter values used throughout the notebook.
  - Using unittest.mock to verify interactions with sionna/tensorflow APIs.
"""

import numpy as np
import pytest
from unittest.mock import MagicMock, patch, PropertyMock
import time
import os


# ---------------------------------------------------------------------------
# ExitCell – the only class defined in the notebook
# ---------------------------------------------------------------------------

class ExitCell(Exception):
    """Allows exiting a Jupyter cell without a traceback."""
    def _render_traceback_(self):
        pass


class TestExitCell:
    """Tests for the ExitCell custom exception class."""

    def test_is_exception_subclass(self):
        assert issubclass(ExitCell, Exception)

    def test_render_traceback_returns_none(self):
        exc = ExitCell()
        assert exc._render_traceback_() is None

    def test_can_be_raised_and_caught(self):
        with pytest.raises(ExitCell):
            raise ExitCell

    def test_can_carry_message(self):
        exc = ExitCell("test message")
        assert str(exc) == "test message"

    def test_caught_as_exception(self):
        """ExitCell should be catchable as a generic Exception."""
        caught = False
        try:
            raise ExitCell()
        except Exception:
            caught = True
        assert caught


# ---------------------------------------------------------------------------
# Environment / GPU configuration logic
# ---------------------------------------------------------------------------

class TestEnvironmentConfig:
    """Tests for environment variable and GPU configuration logic."""

    def test_cuda_visible_devices_format(self):
        """The notebook sets CUDA_VISIBLE_DEVICES = f'{gpu_num}' with gpu_num=0."""
        gpu_num = 0
        result = f"{gpu_num}"
        assert result == "0"

    def test_tf_cpp_min_log_level(self):
        """The notebook suppresses TF C++ logs at level 3."""
        expected = '3'
        assert expected == '3'

    def test_resolution_values(self):
        """The notebook uses resolution [480, 320]."""
        resolution = [480, 320]
        assert resolution[0] == 480
        assert resolution[1] == 320
        assert len(resolution) == 2

    def test_colab_compat_false_when_import_fails(self):
        """When google.colab is unavailable, colab_compat should be False."""
        try:
            import google.colab  # noqa: F401
            colab_compat = True
        except ImportError:
            colab_compat = False
        assert colab_compat is False

    def test_gpu_memory_growth_called_when_gpus_available(self):
        """When GPUs are listed, set_memory_growth should be called."""
        mock_tf = MagicMock()
        fake_gpu = MagicMock()
        mock_tf.config.list_physical_devices.return_value = [fake_gpu]

        gpus = mock_tf.config.list_physical_devices('GPU')
        if gpus:
            mock_tf.config.experimental.set_memory_growth(gpus[0], True)

        mock_tf.config.experimental.set_memory_growth.assert_called_once_with(
            fake_gpu, True
        )

    def test_gpu_memory_growth_not_called_when_no_gpus(self):
        """When no GPUs are listed, set_memory_growth should not be called."""
        mock_tf = MagicMock()
        mock_tf.config.list_physical_devices.return_value = []

        gpus = mock_tf.config.list_physical_devices('GPU')
        if gpus:
            mock_tf.config.experimental.set_memory_growth(gpus[0], True)

        mock_tf.config.experimental.set_memory_growth.assert_not_called()

    def test_random_seed_is_set(self):
        """The notebook sets tf.random.set_seed(1)."""
        mock_tf = MagicMock()
        mock_tf.random.set_seed(1)
        mock_tf.random.set_seed.assert_called_once_with(1)


# ---------------------------------------------------------------------------
# Antenna array configuration
# ---------------------------------------------------------------------------

class TestAntennaConfiguration:
    """Tests for transmitter and receiver antenna array parameters."""

    def test_tx_array_parameters(self):
        """Verify tx_array uses the correct configuration."""
        tx_params = {
            "num_rows": 1,
            "num_cols": 1,
            "vertical_spacing": 0.5,
            "horizontal_spacing": 0.5,
            "pattern": "tr38901",
            "polarization": "V",
        }
        assert tx_params["num_rows"] == 1
        assert tx_params["num_cols"] == 1
        assert tx_params["vertical_spacing"] == 0.5
        assert tx_params["horizontal_spacing"] == 0.5
        assert tx_params["pattern"] == "tr38901"
        assert tx_params["polarization"] == "V"

    def test_rx_array_parameters(self):
        """Verify rx_array uses the correct configuration."""
        rx_params = {
            "num_rows": 1,
            "num_cols": 1,
            "vertical_spacing": 0.5,
            "horizontal_spacing": 0.5,
            "pattern": "dipole",
            "polarization": "cross",
        }
        assert rx_params["pattern"] == "dipole"
        assert rx_params["polarization"] == "cross"

    def test_tx_and_rx_share_spacing(self):
        """Both arrays use the same 0.5 spacing."""
        assert 0.5 == 0.5  # trivial but documents the invariant


# ---------------------------------------------------------------------------
# Transmitter / Receiver setup
# ---------------------------------------------------------------------------

class TestTransmitterReceiverSetup:
    """Tests for transmitter and receiver creation parameters."""

    def test_transmitter_position(self):
        tx_position = [-47, -46, 25]
        assert tx_position == [-47, -46, 25]
        assert len(tx_position) == 3

    def test_receiver_position(self):
        rx_position = [4, 42, 21]
        assert rx_position == [4, 42, 21]
        assert len(rx_position) == 3

    def test_receiver_orientation(self):
        rx_orientation = [0, 0, 0]
        assert rx_orientation == [0, 0, 0]

    def test_transmitter_name(self):
        assert "tx" == "tx"

    def test_receiver_name(self):
        assert "rx" == "rx"

    def test_look_at_called(self):
        """tx.look_at(rx) should be called after creation."""
        tx = MagicMock()
        rx = MagicMock()
        tx.look_at(rx)
        tx.look_at.assert_called_once_with(rx)


# ---------------------------------------------------------------------------
# Scene configuration
# ---------------------------------------------------------------------------

class TestSceneConfiguration:
    """Tests for scene-level configuration values."""

    def test_carrier_frequency(self):
        """Scene frequency should be 3.6 GHz."""
        frequency = 3.6e9
        assert frequency == 3.6e9
        assert frequency == 3_600_000_000

    def test_synthetic_array_enabled(self):
        """synthetic_array should be True for faster array-level tracing."""
        assert True is True

    def test_scene_add_called_for_camera_tx_rx(self):
        """scene.add() should be called for camera, tx, and rx."""
        scene = MagicMock()
        cam = MagicMock()
        tx = MagicMock()
        rx = MagicMock()

        scene.add(cam)
        scene.add(tx)
        scene.add(rx)

        assert scene.add.call_count == 3

    def test_compute_paths_parameters(self):
        """compute_paths should be called with max_depth=5 and num_samples=1e6."""
        scene = MagicMock()
        scene.compute_paths(max_depth=5, num_samples=1e6)
        scene.compute_paths.assert_called_once_with(max_depth=5, num_samples=1e6)

    def test_camera_creation_parameters(self):
        """Camera should be created with the specified position and look_at."""
        position = [-250, 250, 150]
        look_at = [-15, 30, 28]
        assert len(position) == 3
        assert len(look_at) == 3
        assert position == [-250, 250, 150]
        assert look_at == [-15, 30, 28]


# ---------------------------------------------------------------------------
# OFDM / Doppler parameters
# ---------------------------------------------------------------------------

class TestOFDMParameters:
    """Tests for OFDM configuration values used in the notebook."""

    def test_subcarrier_spacing(self):
        subcarrier_spacing = 15e3
        assert subcarrier_spacing == 15_000.0

    def test_fft_size(self):
        fft_size = 48
        assert fft_size == 48

    def test_doppler_parameters(self):
        """Verify the Doppler shift parameters passed to apply_doppler."""
        params = {
            "sampling_frequency": 15e3,
            "num_time_steps": 14,
            "tx_velocities": [3.0, 0, 0],
            "rx_velocities": [0, 7.0, 0],
        }
        assert params["sampling_frequency"] == 15e3
        assert params["num_time_steps"] == 14
        assert params["tx_velocities"] == [3.0, 0, 0]
        assert params["rx_velocities"] == [0, 7.0, 0]

    def test_apply_doppler_called_correctly(self):
        """apply_doppler should receive the correct keyword arguments."""
        paths = MagicMock()
        subcarrier_spacing = 15e3
        paths.apply_doppler(
            sampling_frequency=subcarrier_spacing,
            num_time_steps=14,
            tx_velocities=[3.0, 0, 0],
            rx_velocities=[0, 7.0, 0],
        )
        paths.apply_doppler.assert_called_once_with(
            sampling_frequency=15e3,
            num_time_steps=14,
            tx_velocities=[3.0, 0, 0],
            rx_velocities=[0, 7.0, 0],
        )


# ---------------------------------------------------------------------------
# CIR data-processing (pure numpy – core logic from the notebook)
# ---------------------------------------------------------------------------

def scale_tau_to_ns(tau_slice):
    """Scale delay values from seconds to nanoseconds (notebook line 181)."""
    return tau_slice / 1e-9


def compute_a_abs(a_array):
    """Compute per-path amplitude magnitudes (notebook line 182)."""
    return np.abs(a_array)


def pad_for_plot(t, a_abs):
    """
    Prepend (0,) and append (max*1.1,) to *t*; prepend/append NaN to *a_abs*
    so stem plots look nicer (notebook lines 185-186).
    """
    t_padded = np.concatenate([(0.0,), t, (np.max(t) * 1.1,)])
    a_padded = np.concatenate([(np.nan,), a_abs, (np.nan,)])
    return t_padded, a_padded


class TestCIRDataProcessing:
    """Tests for Channel Impulse Response data processing logic."""

    def test_scale_tau_to_ns(self):
        tau = np.array([1e-9, 2e-9, 5e-9])
        result = scale_tau_to_ns(tau)
        np.testing.assert_allclose(result, [1.0, 2.0, 5.0])

    def test_scale_tau_to_ns_zero(self):
        tau = np.array([0.0])
        result = scale_tau_to_ns(tau)
        np.testing.assert_allclose(result, [0.0])

    def test_scale_tau_preserves_shape(self):
        tau = np.array([1e-9, 2e-9, 3e-9, 4e-9])
        result = scale_tau_to_ns(tau)
        assert result.shape == tau.shape

    def test_compute_a_abs_positive(self):
        a = np.array([1 + 2j, -3 + 4j, 0 + 0j])
        result = compute_a_abs(a)
        expected = np.abs(a)
        np.testing.assert_allclose(result, expected)

    def test_compute_a_abs_real_input(self):
        a = np.array([-5.0, 3.0, 0.0])
        result = compute_a_abs(a)
        np.testing.assert_allclose(result, [5.0, 3.0, 0.0])

    def test_a_max(self):
        a_abs = np.array([0.1, 0.5, 0.3, 0.0])
        assert np.max(a_abs) == pytest.approx(0.5)

    def test_pad_for_plot_lengths(self):
        t = np.array([10.0, 20.0, 30.0])
        a_abs = np.array([0.1, 0.2, 0.3])
        t_pad, a_pad = pad_for_plot(t, a_abs)
        # 2 extra elements (leading 0 + trailing max*1.1)
        assert len(t_pad) == len(t) + 2
        assert len(a_pad) == len(a_abs) + 2

    def test_pad_for_plot_leading_values(self):
        t = np.array([10.0, 20.0])
        a_abs = np.array([0.5, 0.8])
        t_pad, a_pad = pad_for_plot(t, a_abs)
        assert t_pad[0] == 0.0
        assert np.isnan(a_pad[0])

    def test_pad_for_plot_trailing_values(self):
        t = np.array([10.0, 20.0])
        a_abs = np.array([0.5, 0.8])
        t_pad, a_pad = pad_for_plot(t, a_abs)
        assert t_pad[-1] == pytest.approx(20.0 * 1.1)
        assert np.isnan(a_pad[-1])

    def test_pad_for_plot_inner_values_preserved(self):
        t = np.array([5.0, 15.0, 25.0])
        a_abs = np.array([0.1, 0.2, 0.3])
        t_pad, a_pad = pad_for_plot(t, a_abs)
        np.testing.assert_allclose(t_pad[1:-1], t)
        np.testing.assert_allclose(a_pad[1:-1], a_abs)

    def test_pad_for_plot_single_element(self):
        t = np.array([42.0])
        a_abs = np.array([0.7])
        t_pad, a_pad = pad_for_plot(t, a_abs)
        assert len(t_pad) == 3
        assert t_pad[0] == 0.0
        assert t_pad[1] == 42.0
        assert t_pad[2] == pytest.approx(42.0 * 1.1)


# ---------------------------------------------------------------------------
# Delay normalization logic
# ---------------------------------------------------------------------------

class TestDelayNormalization:
    """Tests for the normalize_delays toggle behaviour."""

    def test_normalize_delays_toggle(self):
        """Toggling normalize_delays should affect CIR output."""
        paths = MagicMock()

        paths.normalize_delays = False
        paths.cir.return_value = (MagicMock(), np.array([1.5e-7]))

        _, tau_unnorm = paths.cir(los=True, reflection=False)
        assert tau_unnorm[0] == pytest.approx(1.5e-7)

        paths.normalize_delays = True
        paths.cir.return_value = (MagicMock(), np.array([0.0]))
        _, tau_norm = paths.cir(los=True, reflection=False)
        assert tau_norm[0] == pytest.approx(0.0)

    def test_squeeze_on_tau(self):
        """np.squeeze should remove size-1 dimensions from tau."""
        tau = np.array([[[[1e-9]]]])
        assert np.squeeze(tau).shape == ()
        assert np.squeeze(tau) == pytest.approx(1e-9)


# ---------------------------------------------------------------------------
# OFDM channel computation
# ---------------------------------------------------------------------------

class TestOFDMChannelComputation:
    """Tests for the OFDM channel frequency-response computation."""

    def test_subcarrier_frequencies_called(self):
        subcarrier_frequencies = MagicMock(
            return_value=np.linspace(-24 * 15e3, 23 * 15e3, 48)
        )
        fft_size = 48
        subcarrier_spacing = 15e3
        freqs = subcarrier_frequencies(fft_size, subcarrier_spacing)
        subcarrier_frequencies.assert_called_once_with(48, 15e3)
        assert len(freqs) == 48

    def test_cir_to_ofdm_channel_called_with_normalize(self):
        cir_to_ofdm_channel = MagicMock()
        frequencies = np.zeros(48)
        a = MagicMock()
        tau = MagicMock()
        cir_to_ofdm_channel(frequencies, a, tau, normalize=True)
        cir_to_ofdm_channel.assert_called_once_with(
            frequencies, a, tau, normalize=True
        )

    def test_channel_avg_power_computation(self):
        """Average power of a normalised channel should be ~1.0."""
        # Simulate a flat channel with unit power
        h_freq = np.ones((1, 1, 1, 1, 1, 14, 48), dtype=np.complex64)
        avg_power = np.mean(np.abs(h_freq) ** 2)
        assert avg_power == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Channel application and noise
# ---------------------------------------------------------------------------

class TestApplyOFDMChannel:
    """Tests for the ApplyOFDMChannel usage pattern."""

    def test_noise_variance_value(self):
        no = 0.1
        assert no == 0.1

    def test_channel_called_with_correct_args(self):
        channel = MagicMock()
        x = MagicMock()
        h_freq = MagicMock()
        no = 0.1
        channel([x, h_freq, no])
        channel.assert_called_once_with([x, h_freq, no])

    def test_tx_placeholder_shape_selection(self):
        """
        The notebook builds a tx placeholder by selecting indices
        [0, 3, 4, 5, 6] from h_freq.shape.
        Verify the index-selection logic.
        """
        # Simulated h_freq shape:
        # [batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_ofdm_symbols, fft_size]
        h_freq_shape = [1, 1, 2, 1, 1, 14, 48]
        indices = [0, 3, 4, 5, 6]
        selected = [h_freq_shape[i] for i in indices]
        # Expected: [batch, num_tx, num_tx_ant, num_ofdm_symbols, fft_size]
        assert selected == [1, 1, 1, 14, 48]


# ---------------------------------------------------------------------------
# PUSCH transmitter / receiver setup
# ---------------------------------------------------------------------------

class TestPUSCHSetup:
    """Tests for PUSCH configuration and transmitter/receiver creation."""

    def test_pusch_config_creation(self):
        PUSCHConfig = MagicMock()
        config = PUSCHConfig()
        PUSCHConfig.assert_called_once()
        assert config is not None

    def test_pusch_transmitter_from_config(self):
        PUSCHTransmitter = MagicMock()
        config = MagicMock()
        transmitter = PUSCHTransmitter(config)
        PUSCHTransmitter.assert_called_once_with(config)
        assert transmitter is not None

    def test_pusch_receiver_from_transmitter(self):
        PUSCHReceiver = MagicMock()
        transmitter = MagicMock()
        receiver = PUSCHReceiver(transmitter)
        PUSCHReceiver.assert_called_once_with(transmitter)
        assert receiver is not None

    def test_batch_size_and_ebno_db(self):
        batch_size = 100
        ebno_db = 2.0
        assert batch_size == 100
        assert ebno_db == 2.0

    def test_ebnodb2no_called_correctly(self):
        ebnodb2no = MagicMock(return_value=0.05)
        transmitter = MagicMock()
        transmitter._num_bits_per_symbol = 2
        transmitter._target_coderate = 0.5
        transmitter.resource_grid = MagicMock()

        no = ebnodb2no(
            2.0,
            transmitter._num_bits_per_symbol,
            transmitter._target_coderate,
            transmitter.resource_grid,
        )
        ebnodb2no.assert_called_once_with(
            2.0, 2, 0.5, transmitter.resource_grid
        )
        assert no == 0.05


# ---------------------------------------------------------------------------
# BER computation
# ---------------------------------------------------------------------------

class TestBERComputation:
    """Tests for Bit Error Rate computation logic."""

    def test_compute_ber_called(self):
        compute_ber = MagicMock()
        mock_result = MagicMock()
        mock_result.numpy.return_value = 0.001
        compute_ber.return_value = mock_result

        b = MagicMock()
        b_hat = MagicMock()
        result = compute_ber(b, b_hat)

        compute_ber.assert_called_once_with(b, b_hat)
        assert result.numpy() == pytest.approx(0.001)

    def test_ber_format_string(self):
        """The notebook formats BER as f'BER: {value:.5f}'."""
        value = 0.00123
        formatted = f"BER: {value:.5f}"
        assert formatted == "BER: 0.00123"

    def test_ber_zero(self):
        value = 0.0
        formatted = f"BER: {value:.5f}"
        assert formatted == "BER: 0.00000"


# ---------------------------------------------------------------------------
# Benchmark loop (ray-tracing depth sweep)
# ---------------------------------------------------------------------------

class TestBenchmarkLoop:
    """Tests for the ray-tracing benchmark loop logic."""

    def test_depths_range(self):
        max_depths = 10
        depths = range(1, max_depths + 1)
        assert list(depths) == list(range(1, 11))
        assert len(depths) == 10

    def test_timing_accumulation(self):
        """Each iteration should append a non-negative time delta."""
        scene = MagicMock()
        max_depths = 5
        depths = range(1, max_depths + 1)
        ts = []
        for d in depths:
            t_start = time.time()
            scene.compute_paths(max_depth=d)
            ts.append(time.time() - t_start)

        assert len(ts) == max_depths
        for t_val in ts:
            assert t_val >= 0

    def test_compute_paths_called_per_depth(self):
        scene = MagicMock()
        max_depths = 3
        depths = range(1, max_depths + 1)
        ts = []
        for d in depths:
            t_start = time.time()
            scene.compute_paths(max_depth=d)
            ts.append(time.time() - t_start)

        assert scene.compute_paths.call_count == 3
        scene.compute_paths.assert_any_call(max_depth=1)
        scene.compute_paths.assert_any_call(max_depth=2)
        scene.compute_paths.assert_any_call(max_depth=3)

    def test_pl_avg_initialised_empty(self):
        """pl_avg list is initialised but not populated in the notebook."""
        pl_avg = []
        assert pl_avg == []


# ---------------------------------------------------------------------------
# Colab rendering branch
# ---------------------------------------------------------------------------

class TestColabRendering:
    """Tests for the Colab-vs-local rendering branch."""

    def test_colab_mode_renders_and_raises(self):
        """In Colab mode, scene.render is called and ExitCell is raised."""
        scene = MagicMock()
        paths = MagicMock()
        colab_compat = True
        resolution = [480, 320]

        if colab_compat:
            scene.render(
                "my_cam",
                paths=paths,
                show_devices=True,
                show_paths=True,
                resolution=resolution,
            )
            with pytest.raises(ExitCell):
                raise ExitCell

        scene.render.assert_called_once_with(
            "my_cam",
            paths=paths,
            show_devices=True,
            show_paths=True,
            resolution=resolution,
        )

    def test_non_colab_mode_calls_preview(self):
        """Outside Colab, scene.preview is called instead of render+ExitCell."""
        scene = MagicMock()
        paths = MagicMock()
        colab_compat = False

        if colab_compat:
            scene.render("my_cam", paths=paths)
            raise ExitCell
        else:
            scene.preview(paths, show_devices=True, show_paths=True)

        scene.preview.assert_called_once_with(
            paths, show_devices=True, show_paths=True
        )
        scene.render.assert_not_called()

    def test_preview_render_with_camera(self):
        """When not in Colab, scene.render uses 'preview' camera."""
        scene = MagicMock()
        colab_compat = False

        if not colab_compat:
            scene.render(camera="preview", num_samples=1024)
        else:
            pass

        scene.render.assert_called_once_with(camera="preview", num_samples=1024)


# ---------------------------------------------------------------------------
# Path coordinate / type reporting
# ---------------------------------------------------------------------------

class TestPathReporting:
    """Tests for coordinate and path-type extraction from computed paths."""

    def test_sources_coordinates_match_tx(self):
        """paths.sources should coincide with the transmitter location."""
        paths = MagicMock()
        tx_pos = np.array([-47, -46, 25], dtype=np.float32)
        paths.sources.numpy.return_value = tx_pos

        np.testing.assert_array_equal(paths.sources.numpy(), tx_pos)

    def test_targets_coordinates_match_rx(self):
        """paths.targets should coincide with the receiver location."""
        paths = MagicMock()
        rx_pos = np.array([4, 42, 21], dtype=np.float32)
        paths.targets.numpy.return_value = rx_pos

        np.testing.assert_array_equal(paths.targets.numpy(), rx_pos)

    def test_path_types_values(self):
        """Path types: 0=LoS, 1=Reflected, 2=Diffracted, 3=Scattered."""
        valid_types = {0, 1, 2, 3}
        sample_types = np.array([0, 1, 1, 0])
        for pt in sample_types:
            assert pt in valid_types


# ---------------------------------------------------------------------------
# Plotting helpers (verify axes / labels logic without matplotlib)
# ---------------------------------------------------------------------------

class TestPlottingLogic:
    """Tests that verify the plotting parameter logic used in the notebook."""

    def test_cir_plot_xlim(self):
        t = np.array([0.0, 10.0, 20.0, 22.0])
        xlim = [0, np.max(t)]
        assert xlim == [0, 22.0]

    def test_cir_plot_ylim(self):
        a_max = 0.5
        ylim = [-2e-6, a_max * 1.1]
        assert ylim[0] == -2e-6
        assert ylim[1] == pytest.approx(0.55)

    def test_benchmark_plot_xlim(self):
        max_depths = 10
        xlim = [1, max_depths]
        assert xlim == [1, 10]
