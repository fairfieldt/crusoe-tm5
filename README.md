# crusoe-tm5

What if Transmeta actually implemented a different ISA frontend for the Crusoe? 

This is a collection of tools, reverse engineered spec documents, and an emulator for the Transmeta Crusoe. I'm writing this readme, anything in **docs**/ or anywhere else is AI generated, reader beware. 

**tm5/** has tools for working with flash dumps and update capsules, a decoder and self-contained emulator for the native VLIW isa. 

There's also cms_mod_loader.py which adds a native `RDMSR 0x8086C0DE` instruction to load a dynamic CMS patch (in our case, an rv32gc frontend that loads opensbi)

The linked qemu fork adds a TM5 system target and a machine modeled after the Sony VAIO PCG-C1MSX.

The CMS firmware (at least 4.3.0 from the PCG-C1MSX) has a full disassembler for the ISA, including mnemonics:

[docs/TM5-instruction-set.csv](docs/TM5-instruction-set.csv)
[docs/TM5-instruction-set.pdf](docs/TM5-instruction-set.csv) 
