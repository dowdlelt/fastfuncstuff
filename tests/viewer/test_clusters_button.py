"""+CLUSTERS is held down while the active controller has its cluster window.

One cluster window per controller: a second press brings the open one forward
instead of launching another, and the button follows the controller switch and
the window's own close.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
nib = pytest.importorskip("nibabel")


def test_clusters_button_stays_down_and_refuses_a_second_window(tmp_path):
    from fastfuncstuff.viewer.commands import Aspect
    from fastfuncstuff.viewer.session import ViewerSession
    from fastfuncstuff.viewer.ui.window import ViewerWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    vol = np.random.default_rng(0).normal(0, 1, (12, 12, 8)).astype(np.float32)
    nib.save(nib.Nifti1Image(vol, np.eye(4)), tmp_path / "stat.nii")
    session = ViewerSession(device=torch.device("cpu"))
    session.load(str(tmp_path / "stat.nii"))
    win = ViewerWindow(session)
    try:
        win.refresh(Aspect.ALL)
        win.show()
        app.processEvents()
        button = win.clusters_button
        assert button.isCheckable() and not button.isChecked()
        button.click()
        app.processEvents()
        a = win._active
        assert len(a.manager.cluster_windows()) == 1 and button.isChecked()
        button.click()  # a second press: still one window, still down
        win._new_clusters()  # and the shortcut's route
        app.processEvents()
        assert len(a.manager.cluster_windows()) == 1 and button.isChecked()

        b = win.new_controller()
        app.processEvents()
        assert win._active is b and not button.isChecked()  # B has none
        win.activate(a)
        assert button.isChecked()

        a.manager.cluster_windows()[0].close()  # by its own title bar
        app.processEvents()
        assert not a.manager.cluster_windows() and not button.isChecked()
    finally:
        win.close()
        app.processEvents()
