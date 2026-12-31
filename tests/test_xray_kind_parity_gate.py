"""G12: a receipt kind that `coreglass xray` reads and that has no app/shell exit-code parity case fails here, by its name.

The kinds come from the source of the dispatch, coreglass/xray_parse.py, and of the modules that it reaches by imports. A
kind is covered when a valid and a malformed receipt of it ended alike in the app and in a shell in this run. What counts is
the check that ran to its end and not the row in the table, so a test that skips, or that fails, covers nothing.
"""
import ast
import unittest
from pathlib import Path

import test_gui_parity as gui
from xray import test_kind_exit_parity as parity

from coreglass import xray_parse

PACKAGE = Path(xray_parse.__file__).parent
ADD = "add a Case to CASES in tests/xray/test_kind_exit_parity.py"
# a `kind` in the modules below that names no receipt: a row of the config diff of hf_forensics
NOT_RECEIPTS = {"config-nested-diff"}


def dispatch_source():
    return Path(xray_parse.__file__).read_text(encoding="utf-8")


def imported(source):
    """The modules of coreglass that a module of it imports, in any of the forms of an import."""
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            module = f"coreglass.{node.module or ''}".rstrip(".") if node.level else node.module
            names = [f"{module}.{alias.name}" for alias in node.names] if module == "coreglass" else [module]
        else:
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
        found |= {name.removeprefix("coreglass.") for name in names if name.startswith("coreglass.")}
    return found


def module_source(name):
    return (PACKAGE / f"{name}.py").read_text(encoding="utf-8")


def reader_source(dispatch, read=module_source):
    """The source of the dispatch and of each module that it reaches by imports. None is left out, whatever it looks like."""
    sources, new = {"xray_parse": dispatch}, imported(dispatch)
    while new:
        name = new.pop()
        sources[name] = read(name)
        new |= imported(sources[name]) - sources.keys()
    return "\n".join(sources.values())


def json_names(dispatch):
    """(names that _detect_json gives a receipt, names that have a reader in the table of _parse)."""
    functions = {node.name: node for node in ast.parse(dispatch).body if isinstance(node, ast.FunctionDef)}
    given = {node.value for node in ast.walk(functions["_detect_json"]) if isinstance(node, ast.Return)}
    read = [node.value for node in ast.walk(functions["_parse"]) if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Dict)]
    if len(read) != 1:
        raise AssertionError(f"_parse has {len(read)} tables of readers, and this test reads one")
    # literal_eval raises for a name that is not a plain string, so none can be missed without a word
    return {ast.literal_eval(value) for value in given if value} - {None}, {ast.literal_eval(key) for key in read[0].keys}


def kinds(dispatch, readers):
    """Every receipt kind: the names of the JSON dispatch, and the `kind` of each record that a reader makes."""
    records, unread = gui.receipt_types(readers)
    if unread:
        raise AssertionError(f"write the kind of these records as a plain string, so that this test can see it: {unread}")
    if NOT_RECEIPTS - records:
        raise AssertionError(f"no module has these any more, so take them out of NOT_RECEIPTS: {NOT_RECEIPTS - records}")
    return set().union(records - NOT_RECEIPTS, *json_names(dispatch))


def covered(suite):
    """{kind: the shapes of receipt that ended alike} in a run of this parity suite."""
    class Watched(suite):
        proved = []

    unittest.defaultTestLoader.loadTestsFromTestCase(Watched).run(unittest.TestResult())
    found = {}
    for kind, shape in Watched.proved:
        found.setdefault(kind, set()).add(shape)
    return found


def gate(kinds, found):
    """Fail with the name of each kind that has no valid or no malformed receipt in `found`."""
    lost = [f"{kind}: no parity case with a {shape} receipt that ran and passed" for kind in sorted(kinds)
            for shape in (parity.VALID, parity.MALFORMED) if shape not in found.get(kind, ())]
    if lost:
        raise AssertionError("\n".join([f"{ADD}:", *lost]))


class KindParityGate(unittest.TestCase):
    def test_every_receipt_kind_has_a_valid_and_a_malformed_parity_case(self):
        dispatch = dispatch_source()
        found = kinds(dispatch, reader_source(dispatch))
        parsed = {record["kind"] for path in gui.receipt_files() if (record := xray_parse.parse(path))}
        self.assertEqual(parsed - found, set(), "xray reads a receipt of these kinds, and this test did not find them in the source")
        self.assertGreater(len(parsed), 60)  # so that the gate cannot pass on nothing
        gate(found, covered(parity.KindExitParity))

    def test_each_name_of_the_json_dispatch_has_a_reader(self):
        given, read = json_names(dispatch_source())
        self.assertEqual(given, read)


class TheGateItself(unittest.TestCase):
    """The gate must fail for a kind without a case, and for a case that did not run."""

    @classmethod
    def setUpClass(cls):
        cls.dispatch = dispatch_source()
        cls.readers = reader_source(cls.dispatch)
        cls.kinds = kinds(cls.dispatch, cls.readers)
        cls.found = covered(parity.KindExitParity)

    def lost(self, kinds, found):
        """The (kind, shape) pairs that the gate names."""
        with self.assertRaises(AssertionError) as failed:
            gate(kinds, found)
        head, *lines = str(failed.exception).splitlines()
        self.assertEqual(head, f"{ADD}:")
        return {(line.split(":")[0], shape) for line in lines for shape in (parity.VALID, parity.MALFORMED) if f"a {shape} " in line}

    def test_a_fake_kind_in_the_json_dispatch_is_rejected_by_name(self):
        first = '    schema = d.get("schema")\n'
        table = '"cuda-analyze": _cuda_analyze,'
        self.assertEqual((self.dispatch.count(first), self.dispatch.count(table)), (1, 1))
        fake = self.dispatch.replace(first, f'{first}    if schema == "fake/1":\n        return "fake-json-kind"\n')
        fake = fake.replace(table, f'{table} "fake-json-kind": _cuda_analyze,')
        self.assertEqual(self.lost(kinds(fake, self.readers), self.found),
                         {("fake-json-kind", parity.VALID), ("fake-json-kind", parity.MALFORMED)})

    def test_a_fake_kind_of_a_text_reader_is_rejected_by_name(self):
        fake = f'{self.readers}\ndef _fake(text, path):\n    return {{"tool": "fake", "kind": "fake-text-kind", "attribution": []}}\n'
        self.assertEqual(self.lost(kinds(self.dispatch, fake), self.found),
                         {("fake-text-kind", parity.VALID), ("fake-text-kind", parity.MALFORMED)})

    def test_a_fake_kind_is_rejected_however_its_reader_is_imported(self):
        reader = 'def read(text, path):\n    return {"tool": "fake", "kind": "fake-module-kind", "attribution": []}\n'
        modules = {"fake_reader": reader, "fake_middle": "from .fake_reader import read\n"}
        for line in ("from coreglass.fake_reader import read", "from .fake_reader import read", "from coreglass import fake_reader",
                     "from . import fake_reader", "import coreglass.fake_reader", "from coreglass.fake_middle import read"):
            with self.subTest(line=line):
                fake = f"{self.dispatch}\n{line}\n"
                readers = reader_source(fake, lambda name: modules.get(name) or module_source(name))
                self.assertEqual(self.lost(kinds(fake, readers), self.found),
                                 {("fake-module-kind", parity.VALID), ("fake-module-kind", parity.MALFORMED)})

    def test_a_fake_kind_is_rejected_however_its_reader_makes_the_record(self):
        fake = f"{self.dispatch}\nfrom coreglass.fake_reader import read\n"
        for body in ('return _spans_record("fake", "fake-made-kind", path, [])', 'out = base(text)\n    out["kind"] = "fake-made-kind"',
                     'out = base(text)\n    out.update(tool="fake", kind="fake-made-kind")'):
            with self.subTest(body=body):
                module = f"def read(text, path):\n    {body}\n"
                readers = reader_source(fake, lambda name, module=module: module if name == "fake_reader" else module_source(name))
                self.assertEqual(self.lost(kinds(fake, readers), self.found),
                                 {("fake-made-kind", parity.VALID), ("fake-made-kind", parity.MALFORMED)})

    def test_an_exemption_that_names_nothing_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "config-nested-diff"):
            kinds(self.dispatch, self.readers.replace("config-nested-diff", "renamed"))

    def test_the_readers_are_found_when_the_dispatch_imports_them_relatively(self):
        relative = self.dispatch.replace("from coreglass.", "from .").replace("from coreglass import", "from . import")
        self.assertNotEqual(relative, self.dispatch)
        self.assertEqual(kinds(relative, reader_source(relative)), self.kinds)

    def test_a_skipped_case_covers_nothing(self):
        class OneSkips(parity.KindExitParity):
            def check(self, case, shape, code, reason):
                if (case.file, shape) == ("roofline.json", parity.MALFORMED):
                    self.skipTest("a control of the gate")
                super().check(case, shape, code, reason)

        @unittest.skip("a control of the gate")
        class AllSkip(parity.KindExitParity):
            pass

        self.assertEqual(self.lost(self.kinds, covered(OneSkips)), {("roofline", parity.MALFORMED)})
        self.assertEqual(self.lost(self.kinds, covered(AllSkip)),
                         {(kind, shape) for kind in self.kinds for shape in (parity.VALID, parity.MALFORMED)})

    def test_a_failed_case_covers_nothing(self):
        class OneFails(parity.KindExitParity):
            def check(self, case, shape, code, reason):
                super().check(case, shape, 3 if (case.file, shape) == ("roofline.json", parity.VALID) else code, reason)

        self.assertEqual(self.lost(self.kinds, covered(OneFails)), {("roofline", parity.VALID)})


if __name__ == "__main__":
    unittest.main()
