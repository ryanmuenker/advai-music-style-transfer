import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pretty_midi

from scripts import explore_datasets


class DatasetExplorationTests(unittest.TestCase):
    def explore(self, root):
        return subprocess.run([sys.executable, explore_datasets.__file__, '1', '--root', str(root)],
                              cwd=root, capture_output=True, text=True, timeout=15)

    def test_documented_folders_and_genre_names(self):
        midi = pretty_midi.PrettyMIDI()
        piano = pretty_midi.Instrument(0)
        piano.notes.append(pretty_midi.Note(90, 60, 0, 2))
        midi.instruments.append(piano)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('pop909/POP909/001/001.mid', 'pop909/POP909/001/versions/001-v1.mid',
                         'xmidi_subset/XMIDI_angry_classical_0UXODFK2.midi'):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                midi.write(str(path))
            result = self.explore(root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('| POP909 · pop | 1 | 1 |', result.stdout)
        self.assertIn('| XMIDI · classical | 1 | 1 |', result.stdout)

    def test_empty_tree_explains_where_to_put_files(self):
        with TemporaryDirectory() as directory:
            result = self.explore(Path(directory))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(directory, result.stderr)
        self.assertIn('pop909', result.stderr)
        self.assertIn('xmidi_subset', result.stderr)
        self.assertNotIn('| Dataset', result.stdout)
