#!/usr/bin/env python3
"""Plot a field-sequence recording without ROS: command, probe and actuator model."""

import argparse
import csv
from pathlib import Path

import numpy as np


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def values(rows, column):
    return np.array([float(row[column]) for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', nargs='?', type=Path,
                        help='Main CSV; defaults to latest in measurements/field_sequences')
    parser.add_argument('--save', type=Path, help='Save PNG, PDF or SVG instead of opening a window')
    sensor_options = parser.add_mutually_exclusive_group()
    sensor_options.add_argument('--sensor-config', type=Path,
                               default=Path(__file__).parent / 'config/field_sequence.yaml',
                               help='Recompute probe axes from raw data (default: current package YAML)')
    sensor_options.add_argument('--recorded-sensor', action='store_true',
                               help='Use the original recorded sensor transform instead')
    args = parser.parse_args()
    if args.recorded_sensor:
        args.sensor_config = None
    path = args.csv
    if path is None:
        candidates = [p for p in Path('measurements/field_sequences').glob('*.csv')
                      if not p.name.endswith('.sensor.csv')]
        if not candidates:
            parser.error('No recordings found; supply a main CSV path.')
        path = max(candidates, key=lambda p: p.stat().st_mtime)
    if path.name.endswith('.sensor.csv'):
        parser.error('Supply the main CSV, not the .sensor.csv companion.')
    try:
        rows = [r for r in read_rows(path) if r['stage'] == 'running']
        if not rows:
            parser.error('Recording contains no running samples.')
        time = values(rows, 'elapsed_s')
        sensor_path = path.with_suffix('.sensor.csv')
        if sensor_path.exists():
            sensor = [r for r in read_rows(sensor_path)
                      if time[0] <= float(r['elapsed_s']) <= time[-1]]
            sensor_prefix = 'workspace_'
        else:
            seen = set()
            sensor = []
            for row in rows:
                index = row['sensor_sample_index']
                if row['sensor_valid'] == '1' and index not in seen:
                    sensor.append(row)
                    seen.add(index)
            sensor_prefix = 'sensor_workspace_'

        if args.sensor_config:
            import yaml
            with args.sensor_config.open() as stream:
                config = yaml.safe_load(stream)['field_sequence']['ros__parameters']
            rotation = np.asarray(config['sensor_rotation'], dtype=float).reshape(3, 3)
            scale = np.asarray(config.get('sensor_scale', [1, 1, 1]), dtype=float)
            offset = np.asarray(config.get('sensor_offset_mT', [0, 0, 0]), dtype=float)
            if (not np.isfinite(rotation).all()
                    or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                    or scale.shape != (3,) or offset.shape != (3,)
                    or not np.isfinite(scale).all() or not np.isfinite(offset).all()
                    or np.any(scale <= 0)):
                raise ValueError('Invalid sensor mapping, scale or offset')
            raw_prefix = 'raw_' if sensor_path.exists() else 'sensor_raw_'
            for row in sensor:
                raw = np.array([float(row[raw_prefix + f'B{c}_mT']) for c in 'xyz'])
                transformed = rotation @ (scale * (raw - offset))
                for component, value in zip('xyz', transformed):
                    row[sensor_prefix + f'B{component}_mT'] = value
            print(f'Probe transform override (raw data): {args.sensor_config}')

        import matplotlib
        if args.save:
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 8), layout='constrained')
        for axis, component in zip(axes, 'xyz'):
            suffix = f'B{component}_mT'
            axis.plot(time, values(rows, 'sent_' + suffix), color='black',
                      linestyle='--', linewidth=1.5, label='Command sent')
            axis.plot(time, values(rows, 'model_actual_' + suffix), color='tab:blue',
                      linewidth=1.5, label='Model from measured angles/current')
            if sensor:
                axis.plot(values(sensor, 'elapsed_s'), values(sensor, sensor_prefix + suffix),
                          '.', color='tab:orange', markersize=5, label='Measured probe')
            axis.set_ylabel(f'B{component} [mT]')
            axis.grid(alpha=0.25)
            axis.axhline(0, color='grey', linewidth=0.5)
        # Mark experiment transitions, including the new peak holds.
        previous = None
        for row in rows:
            segment = (row['sequence'], row['cycle'], row['segment'])
            if segment != previous:
                t = float(row['elapsed_s'])
                for axis in axes:
                    axis.axvline(t, color='grey', alpha=0.25, linewidth=0.7)
                axes[0].text(t, 1.02, f'{segment[0]} {segment[2]}', rotation=45,
                             transform=axes[0].get_xaxis_transform(), fontsize=7)
                previous = segment
        axes[-1].set_xlabel('Time since experiment start [s]')
        axes[-1].set_xlim(time[0], time[-1])
        handles, labels = axes[0].get_legend_handles_labels()
        axes[-1].legend(handles, labels, loc='best', fontsize=8)
        title = path.stem + ('\nProbe remapped from raw data' if args.sensor_config else '')
        fig.suptitle(title, fontsize=11)

        actuator_fig, actuator_axes = plt.subplots(
            5, 1, sharex=True, figsize=(11, 10), layout='constrained')
        for index, axis in enumerate(actuator_axes):
            suffix = f'm{index + 1}_deg' if index < 4 else 'current_A'
            actual = values(rows, 'actual_' + suffix)
            commanded = values(rows, 'commanded_' + suffix)
            if index < 4:
                finite = np.isfinite(actual)
                actual[finite] = np.rad2deg(np.unwrap(np.deg2rad(actual[finite])))
                # Hardware follows the shortest angular error. Put the command
                # on the measured revolution to avoid artificial 360-degree gaps.
                commanded = actual + (commanded - actual + 180) % 360 - 180
            axis.plot(time, commanded, '--', color='black', linewidth=1.3,
                      label='Commanded (nearest revolution)' if index < 4 else 'Commanded')
            axis.plot(time, actual, color='tab:blue', linewidth=1.3, label='Actual feedback')
            axis.set_ylabel(f'Magnet {index + 1} [deg]' if index < 4 else 'Coil [A]')
            axis.grid(alpha=0.25)
            axis.legend(loc='best', fontsize=8)
        previous = None
        for row in rows:
            segment = (row['sequence'], row['cycle'], row['segment'])
            if segment != previous:
                for axis in actuator_axes:
                    axis.axvline(float(row['elapsed_s']), color='grey', alpha=0.25,
                                 linewidth=0.7)
                previous = segment
        actuator_axes[-1].set_xlabel('Time since experiment start [s]')
        actuator_axes[-1].set_xlim(time[0], time[-1])
        actuator_fig.suptitle(path.stem + '\nActuator commands and measured feedback', fontsize=11)
        print(f'Recording: {path}\nProbe samples plotted: {len(sensor)}')
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.save, dpi=180)
            print(f'Saved: {args.save}')
            actuator_path = args.save.with_name(args.save.stem + '_actuators' + args.save.suffix)
            actuator_fig.savefig(actuator_path, dpi=180)
            print(f'Saved: {actuator_path}')
        else:
            plt.show()
        plt.close(fig)
        plt.close(actuator_fig)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
