"""Give fonts inside figures unambiguous resource names before translation.

BabelDOC 0.8.2 looks up a form XObject's font by resource name and may find the
page's font instead. LaTeX and matplotlib both use ``F1``; when one is a simple
font and the other a Type0 font, two-byte codes are written back as one byte and
every label in the chart turns into an empty box. Renaming avoids the clash.
Only a disposable copy is changed.
"""
import re
import shutil
import tempfile
from pathlib import Path


def _font_dict(doc, form):
    """Return ``(xref, path)`` of a form's font dictionary, following references."""
    owner, path = form, ""
    for key in ("Resources", "Font"):
        path = f"{path}/{key}" if path else key
        kind, value = doc.xref_get_key(owner, path)
        if kind == "xref":
            owner, path = int(value.split()[0]), ""
        elif kind != "dict":
            return None
    return owner, path


def rename_conflicts(doc, pages):
    """Rename form fonts sharing a name with a font of the other code width."""
    renamed = set()
    for number in pages:
        fonts = {}
        for xref, _, subtype, _, name, _, form in doc.get_page_fonts(number, full=True):
            fonts.setdefault(name, []).append((xref, subtype == "Type0", form))
        # PyMuPDF lists a font object once, hiding aliases. Look names up directly.
        page_fonts = _font_dict(doc, doc.page_xref(number))
        for name, entries in fonts.items() if page_fonts else ():
            owner, path = page_fonts
            kind, value = doc.xref_get_key(owner, f"{path}/{name}" if path else name)
            if kind == "xref":
                xref = int(value.split()[0])
                entries.append((xref, doc.xref_get_key(xref, "Subtype")[1] == "/Type0", 0))
        for name, entries in fonts.items():
            if len({wide for _, wide, _ in entries}) < 2:
                continue
            for xref, _, form in entries:
                if not form or (form, name) in renamed:
                    continue
                found = _font_dict(doc, form)
                stream = doc.xref_stream(form)
                if not found or not stream:
                    continue
                new = f"{name}Z{xref}"
                pattern = rb"/" + re.escape(name.encode()) + rb"(?=\s+[-+.\d]+\s+Tf\b)"
                stream, count = re.subn(pattern, b"/" + new.encode(), stream)
                if not count:
                    continue
                owner, path = found
                # Keep the old entry: the dictionary may be shared with another form.
                doc.xref_set_key(owner, f"{path}/{new}" if path else new, f"{xref} 0 R")
                doc.update_stream(form, stream)
                renamed.add((form, name))
    return len(renamed)


def prepare_input(config):
    """Point ``config`` at a corrected copy. Return its directory handle or None."""
    import pymupdf

    source = Path(config.input_file)
    with pymupdf.open(source) as doc:
        if doc.needs_pass or doc.metadata.get("encryption"):
            return None, 0
        count = rename_conflicts(doc, [i for i in range(len(doc)) if config.should_translate_page(i + 1)])
        if not count:
            return None, 0
        temporary = tempfile.TemporaryDirectory(prefix="zotero-figure-")
        try:
            target = Path(temporary.name) / source.name
            doc.save(target)
            shutil.copystat(source, target)
        except BaseException:
            temporary.cleanup()
            raise
    config.input_file = target
    return temporary, count
