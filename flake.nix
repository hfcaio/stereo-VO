{
  description =
    "SfM Project Development Environment (Python + COLMAP + OpenCV GTK)";

  inputs = { nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11"; };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
			
			pkgs = import nixpkgs {
				system = system;
				overlays = [
					(final: prev: {
							opencv4 = prev.opencv4.override {
							enableGtk3 = true;
						};
					})
				];
			};

      pythonEnv = pkgs.python312.withPackages
        (ps: with ps; [ numpy scipy matplotlib opencv4 ]);

    in {
      devShells.${system}.default = pkgs.mkShell {
        buildInputs = [
          pythonEnv
          pkgs.colmap
          pkgs.opencv4
          pkgs.eigen
          pkgs.pkg-config # Adicione esta linha
        ];

        shellHook = ''
          export QT_QPA_PLATFORM=xcb
        '';
      };
    };
}
