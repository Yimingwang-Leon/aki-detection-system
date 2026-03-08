import unittest
from hl7_message import parse_hl7_message, get_message_type, extract_patient_mrn, extract_creatinine_result


class TestHL7Parser(unittest.TestCase):

    def test_parse_hl7_message(self):
        """Test parsing basic HL7 message"""
        message = b'MSH|^~\\&|SYSTEM||HOSPITAL||20240101120000||ADT^A01|||2.5\rPID|1||123456||DOE^JOHN||19800101|M\r'
        segments = parse_hl7_message(message)

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0][0], 'MSH')
        self.assertEqual(segments[1][0], 'PID')

    def test_get_message_type(self):
        """Test extracting message type"""
        message = b'MSH|^~\\&|SYSTEM||HOSPITAL||20240101120000||ADT^A01|||2.5\r'
        segments = parse_hl7_message(message)
        msg_type = get_message_type(segments)

        self.assertEqual(msg_type, 'ADT^A01')

    def test_extract_patient_mrn(self):
        """Test extracting patient MRN"""
        message = b'MSH|^~\\&|SYSTEM||HOSPITAL||20240101120000||ADT^A01|||2.5\rPID|1||123456||DOE^JOHN\r'
        segments = parse_hl7_message(message)
        mrn = extract_patient_mrn(segments)

        self.assertEqual(mrn, '123456')

    def test_extract_creatinine_result(self):
        """Test extracting creatinine result"""
        message = b'MSH|^~\\&|SYSTEM||HOSPITAL||20240101120000||ORU^R01|||2.5\rPID|1||123456||DOE^JOHN\rOBR|1||||||20240101120000\rOBX|1||CREATININE||85.5\r'
        segments = parse_hl7_message(message)
        result = extract_creatinine_result(segments)

        self.assertIsNotNone(result)
        self.assertEqual(result['mrn'], '123456')
        self.assertEqual(result['creatinine'], 85.5)
        self.assertEqual(result['timestamp'], '20240101120000')


class TestMLLPClient(unittest.TestCase):

    def test_parse_address(self):
        """Test address parsing"""
        from main import HL7Parser

        # This would need mocking for full test
        # Just testing the method in isolation
        parser = HL7Parser.__new__(HL7Parser)
        host, port = parser._parse_address('localhost:8440')

        self.assertEqual(host, 'localhost')
        self.assertEqual(port, 8440)


if __name__ == '__main__':
    unittest.main()
