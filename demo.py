"""Readable live demo using the real simulator and its unmodified run loop.

python demo.py
python demo.py --mode flow
python demo.py --mode stages --at 0x085
python demo.py test/asumr.yo --mode summary
"""
import argparse
import contextlib
import io
from pathlib import Path

from cpu import Y86Simulator


STATUS_NAMES = {1: 'AOK', 2: 'HLT', 3: 'ADR', 4: 'INS'}


class DemoSimulator(Y86Simulator):
    def __init__(self):
        super().__init__()
        self.executed = []

    def fetch(self):
        self.instruction_pc = self.PC
        super().fetch()

    def dump_state(self):
        super().dump_state()
        self.executed.append({
            'pc': self.instruction_pc, 'icode': self.icode,
            'rA': self.rA, 'rB': self.rB,
            'valC': self.valC, 'valP': self.valP,
            'valA': self.valA, 'valB': self.valB,
            'valE': self.valE, 'valM': self.valM, 'Cnd': self.Cnd,
        })


def assembly_listing(text):
    listing = {}
    for line in text.splitlines():
        code, _, assembly = line.partition('|')
        if ':' in code:
            address, data = code.split(':', 1)
            if address.strip() and data.strip():
                listing[int(address, 16)] = assembly.split('#', 1)[0].strip()
    return listing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', nargs='?', default=str(Path(__file__).parent / 'test' / 'abs-asum-cmov.yo'))
    parser.add_argument('--mode', choices=['summary', 'flow', 'steps', 'stages'], default='flow')
    parser.add_argument('--at', type=lambda s: int(s, 0), help='show only the instruction at this address, e.g. 0x085')
    args = parser.parse_args()
    path = Path(args.program)
    text = path.read_text(encoding='utf-8')
    listing = assembly_listing(text)
    sim = DemoSimulator()
    sim.load_program(io.StringIO(text))
    with contextlib.redirect_stdout(io.StringIO()):
        sim.run()

    print(f'Program: {path.name}')
    print(f'{len(sim.trace)} instruction snapshots (including the terminal instruction)')
    previous_regs = {name: 0 for name in sim.REG_NAMES.values()}
    for index, (instruction, state) in enumerate(zip(sim.executed, sim.trace), 1):
        changed = ', '.join(f'{name}={value:#x}' for name, value in state['REG'].items() if value != previous_regs[name]) or '-'
        previous_regs = state['REG']
        if args.mode == 'summary' or (args.at is not None and instruction['pc'] != args.at):
            continue
        if args.mode == 'flow' and instruction['icode'] not in (0, 7, 8, 9):
            continue
        print(f"{index:02d}  {instruction['pc']:#05x}  {listing.get(instruction['pc'], '?'):<28} next={state['PC']:#05x}  {STATUS_NAMES[state['STAT']]}")
        print(f"    REG {changed}   CC={state['CC']}")
        if args.mode == 'stages':
            if instruction['icode'] == 0:
                print('    halt stops at fetch; later stages do not execute.')
            else:
                print(f"    F rA={instruction['rA']:x} rB={instruction['rB']:x} valC={instruction['valC']:#x} valP={instruction['valP']:#x}")
                print(f"    D valA={instruction['valA']:#x} valB={instruction['valB']:#x}")
                print(f"    E valE={instruction['valE']:#x} Cnd={instruction['Cnd']}")
                print(f"    M valM={instruction['valM']:#x}")
                print(f"    W {changed}")
                print(f"    P PC={state['PC']:#x}")

    final = sim.trace[-1]
    print(f"Final: {STATUS_NAMES[final['STAT']]}, PC={final['PC']:#x}, rax={final['REG']['rax']:#x} ({final['REG']['rax']}), rsp={final['REG']['rsp']:#x}")


if __name__ == '__main__':
    main()
