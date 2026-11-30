"""Independent architectural checks in addition to the unchanged course grader."""
import contextlib
import io
import random
import struct
import unittest

from cpu import AOK, HLT, ADR, INS, RAX, RBX, RSP, RNONE, Y86Simulator


MASK = (1 << 64) - 1
SIGN = 1 << 63


def imm(register, value):
    return bytes([0x30, 0xF0 | register]) + struct.pack('<Q', value & MASK)


def displacement(opcode, ra, rb, value):
    return bytes([opcode, ra * 16 + rb]) + struct.pack('<Q', value & MASK)


def run_bytes(code, registers=None, memory=None, size=256):
    sim = Y86Simulator(size)
    sim.memory[:len(code)] = code
    sim.REG.update(registers or {})
    for address, value in (memory or {}).items():
        sim.memory[address:address + 8] = struct.pack('<Q', value & MASK)
    with contextlib.redirect_stdout(io.StringIO()):
        sim.run()
    return sim


class InstructionTests(unittest.TestCase):
    def test_instruction_lengths_and_little_endian_immediate(self):
        sim = run_bytes(imm(RAX, 0x123456789ABCDEF0) + b'\x10\x20\x03\x00')
        self.assertEqual([s['PC'] for s in sim.trace], [10, 11, 13, 13])
        self.assertEqual(sim.REG[RBX], 0x123456789ABCDEF0)
        self.assertEqual(sim.STAT, HLT)

    def test_all_real_registers_and_signed_json(self):
        sim = run_bytes(b''.join(imm(r, -r - 1) for r in range(15)) + b'\x00')
        for register in range(15):
            self.assertEqual(sim.REG[register], (-register - 1) & MASK)
            self.assertEqual(sim.trace[-1]['REG'][sim.REG_NAMES[register]], -register - 1)
        self.assertEqual(sim.REG[RNONE], 0)

    def test_alu_results_and_flags(self):
        # Reference overflow uses sign-bit identities, unlike the simulator's range test.
        rng = random.Random(86)
        values = [0, 1, 2, SIGN - 1, SIGN, SIGN + 1, MASK - 1, MASK]
        pairs = [(a, b) for a in values for b in values]
        pairs += [(rng.getrandbits(64), rng.getrandbits(64)) for _ in range(150)]
        for function in range(4):
            for a, b in pairs:
                with self.subTest(function=function, a=a, b=b):
                    expected = [b + a, b - a, b & a, b ^ a][function] & MASK
                    if function == 0:
                        of = bool((~(a ^ b) & (b ^ expected)) & SIGN)
                    elif function == 1:
                        of = bool(((a ^ b) & (b ^ expected)) & SIGN)
                    else:
                        of = False
                    sim = run_bytes(bytes([0x60 + function, 0x03, 0]), {RAX: a, RBX: b})
                    self.assertEqual(sim.REG[RBX], expected)
                    self.assertEqual(sim.CC, {'ZF': int(expected == 0), 'SF': int(bool(expected & SIGN)), 'OF': int(of)})

    def test_all_conditions_for_moves_and_branches(self):
        for zf in range(2):
            for sf in range(2):
                for of in range(2):
                    expected = [True, bool(zf or sf != of), sf != of, bool(zf), not zf, sf == of, sf == of and not zf]
                    for function, taken in enumerate(expected):
                        for opcode in (0x20, 0x70):
                            with self.subTest(zf=zf, sf=sf, of=of, function=function, opcode=opcode):
                                sim = Y86Simulator(64)
                                code = bytes([opcode + function, 0x03, 0]) if opcode == 0x20 else bytes([opcode + function]) + struct.pack('<Q', 32)
                                sim.memory[:len(code)] = code
                                sim.REG[RAX], sim.REG[RBX] = 42, 7
                                sim.CC = {'ZF': zf, 'SF': sf, 'OF': of}
                                with contextlib.redirect_stdout(io.StringIO()):
                                    sim.run()
                                if opcode == 0x20:
                                    self.assertEqual(sim.REG[RBX], 42 if taken else 7)
                                else:
                                    self.assertEqual(sim.trace[0]['PC'], 32 if taken else 9)
                                self.assertEqual(sim.CC, {'ZF': zf, 'SF': sf, 'OF': of})

    def test_unaligned_memory_and_negative_displacement(self):
        code = displacement(0x40, RAX, RBX, -7) + displacement(0x50, 2, RBX, -7) + b'\x00'
        sim = run_bytes(code, {RAX: MASK, RBX: 128})
        self.assertEqual(sim.memory[121:129], b'\xff' * 8)
        self.assertEqual(sim.REG[2], MASK)
        self.assertEqual(sim.CC, {'ZF': 1, 'SF': 0, 'OF': 0})

    def test_address_calculation_wraps_at_64_bits(self):
        sim = run_bytes(displacement(0x50, RAX, RBX, 129) + b'\x00', {RBX: MASK}, {128: 99})
        self.assertEqual(sim.REG[RAX], 99)
        self.assertEqual(sim.STAT, HLT)

    def test_highest_valid_memory_word(self):
        sim = run_bytes(displacement(0x40, RAX, RBX, 0) + b'\x00', {RAX: 7, RBX: 248})
        self.assertEqual(sim.STAT, HLT)
        self.assertEqual(sim.memory[248:256], struct.pack('<Q', 7))

    def test_push_rsp_uses_old_value(self):
        sim = run_bytes(b'\xa0\x4f\x00', {RSP: 128})
        self.assertEqual(sim.REG[RSP], 120)
        self.assertEqual(sim.memory[120:128], struct.pack('<Q', 128))

    def test_pop_rsp_memory_value_wins(self):
        sim = run_bytes(b'\xb0\x4f\x00', {RSP: 128}, {128: 192})
        self.assertEqual(sim.REG[RSP], 192)

    def test_push_pop_round_trip(self):
        sim = run_bytes(b'\xa0\x0f\xb0\x3f\x00', {RAX: MASK, RSP: 128})
        self.assertEqual(sim.REG[RBX], MASK)
        self.assertEqual(sim.REG[RSP], 128)

    def test_call_ret_return_address_and_stack(self):
        code = b'\x80' + struct.pack('<Q', 16) + b'\x00' + b'\x10' * 6 + b'\x90'
        sim = run_bytes(code, {RSP: 128})
        self.assertEqual([s['PC'] for s in sim.trace], [16, 9, 9])
        self.assertEqual(sim.memory[120:128], struct.pack('<Q', 9))
        self.assertEqual(sim.REG[RSP], 128)


class ExceptionTests(unittest.TestCase):
    def test_halt_stops_without_pc_update(self):
        sim = run_bytes(b'\x00' + imm(RAX, 123))
        self.assertEqual(sim.PC, 0)
        self.assertEqual(sim.REG[RAX], 0)
        self.assertEqual(len(sim.trace), 1)

    def test_invalid_opcode_ifun_and_register_encoding(self):
        for code in (b'\xff', b'\xc0', b'\x01', b'\x11', b'\x27\x03', b'\x64\x03', b'\x77', b'\x20\xf0', b'\x30\x00', b'\xa0\x00', b'\xb0\xff'):
            with self.subTest(code=code):
                sim = run_bytes(code)
                self.assertEqual(sim.STAT, INS)
                self.assertEqual(sim.PC, 0)
                self.assertEqual(len(sim.trace), 1)

    def test_out_of_range_pc(self):
        for pc in (-1, 64, MASK):
            with self.subTest(pc=pc):
                sim = Y86Simulator(64)
                sim.PC = pc
                sim.fetch()
                self.assertEqual(sim.STAT, ADR)

    def test_truncated_register_byte_and_immediate(self):
        for pc, code in ((63, b'\x20'), (63, b'\x70'), (60, b'\x30\xf0\x01\x02')):
            with self.subTest(pc=pc, code=code):
                sim = Y86Simulator(64)
                sim.PC = pc
                sim.memory[pc:pc + len(code)] = code
                with contextlib.redirect_stdout(io.StringIO()):
                    sim.run()
                self.assertEqual(sim.STAT, ADR)
                self.assertEqual(sim.PC, pc)
                self.assertEqual(sim.REG[RAX], 0)

    def test_faulting_push_updates_rsp_but_not_pc_or_memory(self):
        code = b'\xa0\x0f' + imm(RAX, 99)
        sim = run_bytes(code, {RSP: 0, RAX: 42})
        self.assertEqual((sim.STAT, sim.PC, sim.REG[RSP], sim.REG[RAX]), (ADR, 0, MASK - 7, 42))
        self.assertEqual(sim.memory[:len(code)], code)
        self.assertEqual(sim.CC, {'ZF': 1, 'SF': 0, 'OF': 0})

    def test_faulting_call_keeps_pc_and_writes_rsp(self):
        sim = run_bytes(b'\x80' + struct.pack('<Q', 32), {RSP: 0})
        self.assertEqual((sim.STAT, sim.PC, sim.REG[RSP]), (ADR, 0, MASK - 7))

    def test_faulting_load_returns_zero_and_writes_back(self):
        sim = run_bytes(displacement(0x50, RAX, RBX, 0), {RAX: 7, RBX: 249})
        self.assertEqual((sim.STAT, sim.PC, sim.REG[RAX]), (ADR, 0, 0))

    def test_faulting_pop_and_ret(self):
        for code in (b'\xb0\x0f', b'\xb0\x4f', b'\x90'):
            with self.subTest(code=code):
                sim = run_bytes(code, {RSP: 252, RAX: 7})
                self.assertEqual((sim.STAT, sim.PC), (ADR, 0))
                self.assertEqual(sim.REG[RSP], 0 if code == b'\xb0\x4f' else 260)
                if code == b'\xb0\x0f':
                    self.assertEqual(sim.REG[RAX], 0)

    def test_invalid_store_is_atomic(self):
        code = displacement(0x40, RAX, RBX, 0)
        sim = run_bytes(code, {RAX: MASK, RBX: 252}, {248: 123})
        self.assertEqual((sim.STAT, sim.PC), (ADR, 0))
        self.assertEqual(sim.memory[248:256], struct.pack('<Q', 123))

    def test_jump_to_invalid_address_faults_on_next_fetch(self):
        sim = run_bytes(b'\x70' + struct.pack('<Q', 256))
        self.assertEqual([s['STAT'] for s in sim.trace], [AOK, ADR])
        self.assertEqual(sim.PC, 256)


if __name__ == '__main__':
    unittest.main()
