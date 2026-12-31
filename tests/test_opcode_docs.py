"""Check the executable examples and status inventory in both language editions."""
import re
import unittest
from pathlib import Path
from tools.dispatch import assemble
from tools.control import LAYOUT, unpack


class OpcodeDocs(unittest.TestCase):
    def test_docs(self):
        docs = Path(__file__).resolve().parents[1] / 'docs'
        versions = []
        for fname in ('opcodes.md', 'opcodes.en.md'):
            text = (docs / fname).read_text(encoding='utf-8')
            entries = re.findall(r'^### (0x[0-9a-f]{2}) · ([A-Z_]+) · [^\n]+\n\n[^\n]+\n\n```text\n([^\n]+)\n(0x[0-9a-f]{16})\n```', text, re.M)
            self.assertEqual(len(entries), 16)
            self.assertEqual({row[1] for row in entries}, set(LAYOUT))
            for low, name, assembly, word in entries:
                value = int(word, 16)
                self.assertEqual(value & 255, int(low, 16))
                self.assertEqual(assemble(assembly)[0], value)
                self.assertEqual(unpack(value)['op'], name)
            groups = [re.split(r'、|, ', line.split('|')[2]) for line in text.splitlines()
                      if line.startswith('|') and len(line.split('|')) == 5
                      and line.split('|')[2].split('、')[0].split(', ')[0] in LAYOUT]
            self.assertCountEqual(sum(groups, []), LAYOUT.keys())
            versions.append((entries, groups))
        self.assertEqual(*versions)
