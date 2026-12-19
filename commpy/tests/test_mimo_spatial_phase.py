"""Spatial phase parameters must define physically valid MIMO correlations."""

import numpy as np
import pytest

from commpy.channels import MIMOFlatChannel


def configure(channel, kind, t, r):
    if kind == 'rayleigh':
        channel.expo_corr_rayleigh_fading(t, r, betat=0.4, betar=0.7)
    else:
        mean = np.array([[1, 1j, 1], [1j, 1, 1j]])
        channel.expo_corr_rician_fading(mean, 3, t, r, betat=0.4, betar=0.7)


@pytest.mark.parametrize('kind', ['rayleigh', 'rician'])
@pytest.mark.parametrize('side', ['t', 'r'])
@pytest.mark.parametrize('invalid', [0.5, np.nan, 1.01])
def test_invalid_spatial_phase_does_not_reconfigure_channel(kind, side, invalid):
    channel = MIMOFlatChannel(3, 2)
    original = channel.fading_param
    values = {'t': 1.0, 'r': 1.0}
    values[side] = invalid
"""Spatial phase parameters must define physically valid MIMO correlations."""

import numpy as np
import pytest

from commpy.channels import MIMOFlatChannel


def configure(channel, kind, t, r):
    if kind == 'rayleigh':
        channel.expo_corr_rayleigh_fading(t, r, betat=0.4, betar=0.7)
    else:
        mean = np.array([[1, 1j, 1], [1j, 1, 1j]])
        channel.expo_corr_rician_fading(mean, 3, t, r, betat=0.4, betar=0.7)


@pytest.mark.parametrize('kind', ['rayleigh', 'rician'])
@pytest.mark.parametrize('side', ['t', 'r'])
@pytest.mark.parametrize('invalid', [0.5, np.nan, 1.01])
def test_invalid_spatial_phase_does_not_reconfigure_channel(kind, side, invalid):
    channel = MIMOFlatChannel(3, 2)
    original = channel.fading_param
    values = {'t': 1.0, 'r': 1.0}
    values[side] = invalid

    with pytest.raises(ValueError, match=r'abs\(' + side + r'\) must be one'):
        configure(channel, kind, **values)

    assert channel.fading_param is original


@pytest.mark.parametrize('kind', ['rayleigh', 'rician'])
@pytest.mark.parametrize('t,r', [(1, -1), (np.exp(0.3j), np.exp(-0.8j))])
def test_unit_spatial_phases_match_hermitian_correlation(kind, t, r):
    channel = MIMOFlatChannel(3, 2)
    configure(channel, kind, t, r)
    _, rt, rr = channel.fading_param

    for size, phase, beta, scale, matrix in [
        (3, t, 0.4, 0.25 if kind == 'rician' else 1, rt),
        (2, r, 0.7, 1, rr),
    ]:
        offset = np.arange(size)[None, :] - np.arange(size)[:, None]
        expected = scale * np.exp(1j * np.angle(phase) * offset - beta * np.abs(offset))
        np.testing.assert_allclose(matrix, expected, atol=1e-14)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-14)
        assert np.min(np.linalg.eigvalsh(matrix)) >= 0
    assert channel.k_factor == pytest.approx(3 if kind == 'rician' else 0)

    with pytest.raises(ValueError, match=r'abs\(' + side + r'\) must be one'):
        configure(channel, kind, **values)

    assert channel.fading_param is original


@pytest.mark.parametrize('kind', ['rayleigh', 'rician'])
@pytest.mark.parametrize('t,r', [(1, -1), (np.exp(0.3j), np.exp(-0.8j))])
def test_unit_spatial_phases_match_hermitian_correlation(kind, t, r):
    channel = MIMOFlatChannel(3, 2)
    configure(channel, kind, t, r)
    _, rt, rr = channel.fading_param

    for size, phase, beta, scale, matrix in [
        (3, t, 0.4, 0.25 if kind == 'rician' else 1, rt),
        (2, r, 0.7, 1, rr),
    ]:
        offset = np.arange(size)[None, :] - np.arange(size)[:, None]
        expected = scale * np.exp(1j * np.angle(phase) * offset - beta * np.abs(offset))
        np.testing.assert_allclose(matrix, expected, atol=1e-14)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-14)
        assert np.min(np.linalg.eigvalsh(matrix)) >= 0
    assert channel.k_factor == pytest.approx(3 if kind == 'rician' else 0)
