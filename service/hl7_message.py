def parse_hl7_message(message: bytes):
    """
    Parses an HL7 message into its segments.

    Args:
        message (bytes): The HL7 message as bytes.

    Returns:
        List[str]: A list of HL7 segments as strings.
    """
    # Decode the message from bytes to string
    message_str = message.decode(encoding='utf-8')

    # Split the message into segments
    segments_raw = message_str.split('\r')

    segments_list = [s for s in segments_raw if s]

    segments = []
    for segment in segments_list:
        segments.append(segment.split('|'))

    return segments

def get_message_type(segments: list):
    """
    Extracts the message type from HL7 segments.

    Args:
        segments (list): List of HL7 segments.

    Returns:
        str: The message type
    """
    if not segments:
        return None
    if segments[0][0] != 'MSH':
        return None
    if len(segments[0]) <= 8:
        return None
    return segments[0][8]


def extract_patient_mrn(segments: list):
    """
    Extracts the patient mrn from HL7 segments.

    Args:
        segments (list): List of HL7 segments.

    Returns:
        str: The patient mrn
    """
    for segment in segments:
        if segment[0] == 'PID':
            if len(segment) > 3:
                mrn_str = segment[3]
                if mrn_str:
                    return mrn_str
                
    return None

def extract_creatinine_result(segments: list):
    """
    Extracts the creatinine result from HL7 segments if message type is ORU^R01.

    Args:
        segments (list): List of HL7 segments.

    Returns:
        dict: {'mrn' : int, 'timestamp' : str, 'creatinine' : float}
    """
    mrn = extract_patient_mrn(segments)

    timestamp = None
    creatinine = None
    for segment in segments:
        if segment[0] == 'OBR' and len(segment) > 7 and segment[7]:
            timestamp = segment[7]

        elif segment[0] == 'OBX' and len(segment) > 5:
            if 'CREATININE' in segment[3] and segment[5]:
                creatinine = float(segment[5])

    if mrn and timestamp and creatinine:
        return {
            'mrn': mrn,
            'timestamp': timestamp,
            'creatinine': creatinine
        }
                
    return None
