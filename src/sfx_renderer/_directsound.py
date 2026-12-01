"""Offline access to the Windows ParamEq DMO used by Laser Peak."""
from __future__ import annotations

import ctypes as ct
import struct
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from uuid import UUID

import numpy as np

_Pointer = ct.c_void_p
_DWORD = ct.c_uint32
_HRESULT = ct.c_long
_GUID = ct.c_ubyte * 16
_RPC_E_CHANGED_MODE = -2147417850


def _guid(value: str) -> _GUID:
    return _GUID.from_buffer_copy(UUID(value).bytes_le)


class _MediaType(ct.Structure):
    _fields_ = [
        ("major_type", _GUID), ("subtype", _GUID),
        ("fixed_size_samples", ct.c_int32), ("temporal_compression", ct.c_int32),
        ("sample_size", _DWORD), ("format_type", _GUID),
        ("unknown", _Pointer), ("format_size", _DWORD), ("format_data", _Pointer),
    ]


def _method(obj: _Pointer, index: int, result_type, *arg_types):
    vtable = ct.cast(obj, ct.POINTER(ct.POINTER(_Pointer))).contents
    return ct.WINFUNCTYPE(result_type, _Pointer, *arg_types)(vtable[index])


def _check(result: int) -> None:
    if result < 0:
        raise OSError(f"DirectSound ParamEq HRESULT 0x{result & 0xFFFFFFFF:08X}")


def _query_interface(obj: _Pointer, iid: str) -> _Pointer:
    interface = _Pointer()
    query = _method(obj, 0, _HRESULT, _Pointer, _Pointer)
    _check(query(obj, ct.byref(_guid(iid)), ct.byref(interface)))
    return interface


@contextmanager
def open_param_eq(sample_rate: int, channels: int) -> Iterator[Callable[[np.ndarray, float, float, float], None]]:
    """Yield an in-place float PCM processor and release COM on the calling thread."""
    ole = ct.WinDLL("ole32")
    initialized = ole.CoInitializeEx(None, 2)
    # RPC_E_CHANGED_MODE means this thread already has a COM apartment.
    if initialized != _RPC_E_CHANGED_MODE:
        _check(initialized)

    media = _Pointer()
    params = _Pointer()
    inplace = _Pointer()
    try:
        clsid = _guid("120ced89-3bf4-4173-a132-3cb406cf3231")
        iid_media = _guid("d8ad0f58-5494-4102-97c5-ec798e59bcf4")
        _check(ole.CoCreateInstance(ct.byref(clsid), None, 1, ct.byref(iid_media), ct.byref(media)))
        params = _query_interface(media, "c03ca9fe-fe90-4204-8078-82334cd177da")
        inplace = _query_interface(media, "651b9ad0-0fc7-4aa9-9538-d89931010741")

        frame_bytes = channels * 4
        wave_format = ct.create_string_buffer(struct.pack(
            "<HHIIHHH", 3, channels, sample_rate, sample_rate * frame_bytes, frame_bytes, 32, 0,
        ))
        media_type = _MediaType(
            _guid("73647561-0000-0010-8000-00aa00389b71"),  # MediaType_Audio
            _guid("00000003-0000-0010-8000-00aa00389b71"),  # IEEE float
            1, 0, frame_bytes,
            _guid("05589f81-c356-11ce-bf01-00aa0055595a"),  # WaveFormatEx
            None, 18, ct.addressof(wave_format),
        )
        for index in (8, 9):  # IMediaObject::SetInputType and SetOutputType
            set_type = _method(media, index, _HRESULT, _DWORD, _Pointer, _DWORD)
            _check(set_type(media, 0, ct.byref(media_type), 0))

        set_parameters = _method(params, 3, _HRESULT, _Pointer)
        process_in_place = _method(inplace, 3, _HRESULT, _DWORD, _Pointer, ct.c_int64, _DWORD)

        def process(block: np.ndarray, frequency: float, bandwidth: float, gain_db: float) -> None:
            eq = (ct.c_float * 3)(frequency, bandwidth, gain_db)
            _check(set_parameters(params, ct.byref(eq)))
            _check(process_in_place(inplace, block.nbytes, block.ctypes.data, 0, 0))

        yield process
    finally:
        for obj in (inplace, params, media):
            if obj:
                _method(obj, 2, _DWORD)(obj)
        if initialized >= 0:
            ole.CoUninitialize()
