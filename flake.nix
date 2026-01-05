{
  description =
    "SfM Project Development Environment (Python + COLMAP + OpenCV GTK)";

  inputs = { nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11"; };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";

      pkgs = import nixpkgs { inherit system; };

      pythonEnv = pkgs.python312.withPackages
        (ps: with ps; [ numpy scipy matplotlib opencv4 ]);

    in {
      devShells.${system}.default = pkgs.mkShell {
        buildInputs = [ pythonEnv pkgs.colmap pkgs.opencv4 pkgs.eigen ];

        shellHook = ''
          export QT_QPA_PLATFORM=xcb
        '';
      };
    };
}
