"""Recording contracts can be checked without ROS or connected hardware."""

import csv
import io
from types import SimpleNamespace

import pytest

from hybnetic_probelocalization.record_csv import HEADER, JOINTS, Snapshot, parse_sample


def state(fallback=False):
    return Snapshot(SimpleNamespace(orientation_xyzw=[0, 0, 0, 1],
                                   model_frame='rego_link', sensor_frame='probe_sensor',
                                   initial_position=[0.01, 0, 0], max_age=0.5,
                                   allow_command_current=fallback))


def test_firmware_units_and_counters():
    stamp, field, accel, errors = parse_sample('100,1,-2,3,0,0,1,4\r\n')
    assert stamp == 100 and errors == 4
    assert field == [0.001, -0.002, 0.003]
    assert accel == [0, 0, 9.80665]


@pytest.mark.parametrize('line', ['t_ms,Bx_mT,By_mT,Bz_mT,Ax_g,Ay_g,Az_g,errors',
                                  '1,2,3', '1,nan,2,3,0,0,1,0',
                                  '-1,1,2,3,0,0,1,0', '1,1,2,3,0,0,1,0.1'])
def test_bad_firmware_record(line):
    with pytest.raises(ValueError):
        parse_sample(line)


def test_missing_inputs_not_silently_zeroed():
    row = state().row(1_000_000_000)
    assert row['inputs_ready'] == 0
    assert 'magnet_1_rad' not in row
    assert 'coil_used_a' not in row


def test_partial_joint_feedback_preserves_individual_ages():
    snapshot = state()
    for joint in JOINTS:
        snapshot.joints[joint] = (0.2, 100_000_000, 123)
    snapshot.joints[JOINTS[0]] = (0.3, 1_000_000_000, 124)
    snapshot.measured = (0.5, 1_000_000_000)
    row = snapshot.row(1_000_000_000)
    assert 'stale_magnet_2_joint' in row['invalid_reasons']
    assert 'stale_magnet_1_joint' not in row['invalid_reasons']


def test_current_fallback_requires_explicit_flag_and_fresh_data():
    snapshot = state()
    snapshot.command = (0.4, 1_000_000_000)
    assert snapshot.row(1_000_000_000)['coil_source'] == 'unavailable'
    snapshot.args.allow_command_current = True
    assert snapshot.row(1_000_000_000)['coil_source'] == 'command'
    snapshot.measured = (0.3, 1_000_000_000)
    assert snapshot.row(1_000_000_000)['coil_source'] == 'measured'
    assert snapshot.row(2_000_000_000)['coil_source'] == 'unavailable'


def test_orientation_frame_and_age_and_csv_schema():
    snapshot = state()
    for joint in JOINTS:
        snapshot.joints[joint] = (0.2, 1_000_000_000, 123)
    snapshot.measured = (0.3, 1_000_000_000)
    row = snapshot.row(1_000_000_000)
    assert row['inputs_ready'] == 1
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=HEADER)
    writer.writeheader()
    writer.writerow(row)
    assert next(csv.DictReader(io.StringIO(output.getvalue())))['initial_x_m'] == '0.01'
    snapshot.orientation = ([0, 0, 0, 1], 0, 0, 'world')
    row = snapshot.row(1_000_000_000)
    assert 'orientation_frame_mismatch' in row['invalid_reasons']
    assert 'stale_orientation' in row['invalid_reasons']
