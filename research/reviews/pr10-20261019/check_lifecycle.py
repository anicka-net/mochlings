from pathlib import Path
import tempfile
from mochi.terrarium.session import TerrariumSession

session = TerrariumSession(checkpoint_path='checkpoints/grounding/childes_mvp07b_bridge.pt', seed=42, device='cpu')
generated = []
def stub(text):
    generated.append(text)
    return f'generated-{len(generated)}'
session.handle_say = stub
speech = {'command': 'say', 'text': 'Hello', 'player_seq': 1}
with tempfile.TemporaryDirectory(prefix='mochi-pr10-lifecycle-') as directory:
    saved = str(Path(directory) / 'world.json')
    assert session.dispatch_command({'command': 'save_world', 'filepath': saved})['status'] == 'ok'
    first = session.dispatch_command(speech)
    try:
        session.dispatch_command({'command': 'load_world', 'filepath': str(Path(directory) / 'missing.json'), 'player_seq': 2})
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('missing load unexpectedly succeeded')
    assert session.dispatch_command(speech) == first
    assert len(generated) == 1
    print('PASS: failed load preserves original replay ACK and generation count')
    assert session.dispatch_command({'command': 'load_world', 'filepath': saved, 'player_seq': 2})['status'] == 'ok'
    assert session._last_say_ack is None
    assert session.dispatch_command(speech)['mochi_response'] == 'generated-2'
    print('PASS: successful load clears replay cache and permits fresh speech')
    session.reset_world(seed=42)
    assert session._last_say_ack is None
    assert session.dispatch_command(speech)['mochi_response'] == 'generated-3'
    print('PASS: reset clears replay cache and permits fresh speech')
