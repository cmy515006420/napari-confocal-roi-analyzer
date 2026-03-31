"""Small launcher that opens napari for later PyInstaller packaging."""

from __future__ import annotations

import napari


def main() -> None:
    napari.run()


if __name__ == "__main__":
    viewer = napari.Viewer()
    main()
