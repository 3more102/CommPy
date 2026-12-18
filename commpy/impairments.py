# Authors: CommPy contributors
# License: BSD 3-Clause

"""
============================================
Impairments (:mod:`commpy.impairments`)
============================================

.. autosummary::
   :toctree: generated/

   add_frequency_offset     -- Add frequency offset impairment.

"""

from math import copysign, fmod, isfinite
from numpy import exp, pi, arange

__all__ = ['add_frequency_offset']

def add_frequency_offset(waveform, Fs, delta_f):
    """
    Add frequency offset impairment to input signal.

    Parameters
    ----------
    waveform : 1D ndarray of floats
        Input signal.

    Fs : float
        Finite, positive sampling frequency (in Hz).

    delta_f : float
        Finite frequency offset (in Hz). Integer multiples of Fs alias to zero.

    Returns
    -------
    output_waveform : 1D ndarray of complex values
        Output signal with frequency offset.
    """

    if not isfinite(Fs) or Fs <= 0:
        raise ValueError("Sampling frequency must be finite and positive.")
    if not isfinite(delta_f):
        raise ValueError("Frequency offset must be finite.")
    # Reduce before multiplying by 2*pi; a very large equivalent offset
    # otherwise loses its residual phase in floating-point arithmetic.
    aliased_hz = fmod(delta_f, Fs)
    if abs(aliased_hz) > Fs / 2:
        aliased_hz -= copysign(Fs, aliased_hz)
    aliased_cycles = aliased_hz / Fs
    output_waveform = waveform * exp(1j * 2 * pi * aliased_cycles * arange(len(waveform)))
    return output_waveform
