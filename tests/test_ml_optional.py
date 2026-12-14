"""Real training smoke test, skipped only when the optional dependency is absent."""
import json
import pytest


def test_training_and_prediction(tmp_path):
    pytest.importorskip('torch')
    from smart_note.models.trajectory import train, predict
    from smart_note.models.dataset import read_table
    for name, session in [('train', 'round1'), ('validation', 'round2')]:
        folder = tmp_path / 'dataset' / name
        folder.mkdir(parents=True)
        (folder / 'metadata.json').write_text(json.dumps({'session_id': session}))
        (folder / 'imu.csv').write_text('timestamp_ns,ax,ay,az,gx,gy,gz\n' + ''.join(
            f'{i * 10000000},0.1,0,9.81,0,0,0.1\n' for i in range(30)))
        (folder / 'trajectory.csv').write_text('timestamp_ns,x_mm,y_mm,pen_down\n' + ''.join(
            f'{i * 10000000},{i * .1},0,1\n' for i in range(30)))
    model = train(tmp_path / 'dataset', tmp_path / 'model.pt', ['round2'], epochs=1)
    output = predict(model, tmp_path / 'dataset' / 'validation' / 'imu.csv', tmp_path / 'prediction.csv')
    values = read_table(output, ['timestamp_ns', 'x_mm', 'y_mm', 'pen_probability'])
    assert values.shape == (30, 4)
    assert values[0, 1] == 0 and values[0, 2] == 0
