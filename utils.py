import argparse
import os
import struct
import json
import zlib
import numpy as np

RAD_MAGIC = 0x30444152        # 'RAD0'
RAD_CHUNK_MAGIC = 0x43444152  # 'RADC'

class RadDecoder:
    def __init__(self):
        self.meta = None
        # This will hold the combined, high-performance data arrays at the end
        self.combined_data = {}

    def decode(self, file_path):
        # Temporary registry to collect arrays chunk by chunk
        chunk_accumulator = {}

        with open(file_path, 'rb') as f:
            # 1. Read Main Header
            magic = struct.unpack('<I', f.read(4))[0]
            if magic != RAD_MAGIC:
                raise ValueError(f"Invalid RAD magic: {hex(magic)}")

            meta_len = struct.unpack('<I', f.read(4))[0]
            meta_json = f.read(meta_len).decode('utf-8')
            self.meta = json.loads(meta_json)
            
            # Align to 8-byte boundary after JSON
            f.seek((f.tell() + 7) & ~7)

            # 2. Process Chunks
            while True:
                chunk_magic_bytes = f.read(4)
                if not chunk_magic_bytes: 
                    break
                
                chunk_magic = struct.unpack('<I', chunk_magic_bytes)[0]
                if chunk_magic != RAD_CHUNK_MAGIC:
                    break

                # Read Chunk Meta
                chunk_meta_len = struct.unpack('<I', f.read(4))[0]
                chunk_meta_json = f.read(chunk_meta_len).decode('utf-8')
                chunk_meta = json.loads(chunk_meta_json)
                
                f.seek((f.tell() + 7) & ~7) # Align
                payload_len = struct.unpack('<Q', f.read(8))[0]
                payload_start = f.tell()

                count = chunk_meta['count']

                # 3. Process Properties within Chunk
                for prop in chunk_meta['properties']:
                    prop_name = prop['property']
                    f.seek(payload_start + prop['offset'])
                    raw_bytes = f.read(prop['bytes'])
                    
                    # Decompress raw deflate data (wbits=-15 handles raw streams cleanly)
                    if prop.get('compression') == 'gz':
                        raw_bytes = zlib.decompress(raw_bytes, -15)

                    # Decode based on encoding type
                    decoded_array = self._decode_property(
                        raw_bytes, 
                        prop['encoding'], 
                        prop_name, 
                        count,
                        prop.get('min'),
                        prop.get('max')
                    )
                    
                    if decoded_array is not None:
                        if prop_name not in chunk_accumulator:
                            chunk_accumulator[prop_name] = []
                        chunk_accumulator[prop_name].append(decoded_array)
                
                # Move to the exact boundary tracking the end of this entire chunk
                f.seek(payload_start + ((payload_len + 7) & ~7))

        # 4. Safe Concatenation
        for prop_name, array_list in chunk_accumulator.items():
            # Filter array_list one final time to guarantee no lingering Nones
            clean_list = [arr for arr in array_list if arr is not None]
            if not clean_list:
                continue
                
            concatenated = np.concatenate(clean_list, axis=0)
            
            # Final rigid type assignment
            if prop_name == 'child_count':
                self.combined_data['child_count'] = concatenated.astype(np.uint16)
            elif prop_name == 'child_start':
                self.combined_data['child_start'] = concatenated.astype(np.uint32)
            else:
                self.combined_data[prop_name] = concatenated

    def _decode_property(self, data, encoding, name, count, p_min, p_max):
        dims = 3
        if name in ['alpha', 'sh_label', 'child_count', 'child_start']: dims = 1
        if name == 'orientation' and encoding != 'oct88r8': dims = 4

        if encoding == 'f32_lebytes':
            total_elements = dims * count
            raw_flat = np.frombuffer(data, dtype=np.uint8).reshape(4, total_elements)
            reconstructed = raw_flat.T.copy().view(np.float32).reshape(count, dims)
            return reconstructed

        elif encoding == 'f16':
            return np.frombuffer(data, dtype=np.float16).reshape(count, dims)

        elif encoding == 'f32':
            return np.frombuffer(data, dtype=np.float32).reshape(count, dims)

        elif encoding == 'u16':
            return np.frombuffer(data, dtype=np.uint16).reshape(dims, count).T

        elif encoding == 'u32':
            return np.frombuffer(data, dtype=np.uint32).reshape(dims, count).T

        elif encoding == 'r8' or encoding == 'r8_delta':
            arr = np.frombuffer(data, dtype=np.uint8).reshape(dims, count).T
            if encoding == 'r8_delta':
                arr = np.cumsum(arr, axis=0, dtype=np.uint8)
            return (arr.astype(np.float32) / 255.0) * (p_max - p_min) + p_min

        elif encoding == 'oct88r8':
            return self._decode_oct88r8(data, count)

        return None

    def _decode_oct88r8(self, data, count):
        # Raw 3-byte layout placeholder for rotation mappings
        return np.frombuffer(data, dtype=np.uint8).reshape(count, 3)
    
    def to_ply(self, output_path):
        """Converts the uncompressed internal data into a standard 3DGS PLY file."""
        if 'center' not in self.combined_data:
            raise ValueError("No center (XYZ positions) data available to export.")

        centers = self.combined_data['center']
        num_splats = centers.shape[0]

        # Extract or default missing basic attributes
        scales = self.combined_data.get('scales', np.zeros((num_splats, 3), dtype=np.float32))
        child_count = self.combined_data.get('child_count', np.zeros((num_splats, 1), dtype=np.uint16))
        child_start = self.combined_data.get('child_start', np.zeros((num_splats, 1), dtype=np.uint16))
        
        # If rotation is still in raw oct88r8 bytes, default to unrotated elements [w=1, x=0, y=0, z=0]
        orientations = self.combined_data.get('orientation')
        if orientations is len(orientations) and orientations.shape[1] == 3:
            # Handle default identity quaternion initialization if oct decompression is skipped
            quats = np.zeros((num_splats, 4), dtype=np.float32)
            quats[:, 0] = 1.0  # w component
        elif orientations is not None and orientations.shape[1] == 4:
            quats = orientations
        else:
            quats = np.zeros((num_splats, 4), dtype=np.float32)
            quats[:, 0] = 1.0

        # Handle opacities (alpha) - mapping directly or logit transform if required by viewer
        opacities = self.combined_data.get('alpha', np.ones((num_splats, 1), dtype=np.float32))

        # Handle primary colors (features_dc)
        rgb = self.combined_data.get('rgb', np.zeros((num_splats, 3), dtype=np.float32))

        # Re-pack everything smoothly into structured datatypes for lightning-fast disk writes
        ply_dtypes = [
            ('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('f_dc_0', 'f4'), ('f_dc_1', 'f4'), ('f_dc_2', 'f4'),
            ('opacity', 'f4'),
            ('scale_0', 'f4'), ('scale_1', 'f4'), ('scale_2', 'f4'),
            ('rot_0', 'f4'), ('rot_1', 'f4'), ('rot_2', 'f4'), ('rot_3', 'f4'), 
            ('child_count', 'u2'), ('child_start', 'u4')
        ]

        # Create structured array buffer
        vertex_data = np.zeros(num_splats, dtype=ply_dtypes)

        # Assign values
        vertex_data['x'] = centers[:, 0]
        vertex_data['y'] = centers[:, 1]
        vertex_data['z'] = centers[:, 2]
        
        # DC fields expect the raw spherical harmonics form
        vertex_data['f_dc_0'] = rgb[:, 0]
        vertex_data['f_dc_1'] = rgb[:, 1]
        vertex_data['f_dc_2'] = rgb[:, 2]

        vertex_data['opacity'] = opacities[:, 0]

        vertex_data['scale_0'] = scales[:, 0]
        vertex_data['scale_1'] = scales[:, 1]
        vertex_data['scale_2'] = scales[:, 2]

        # Standard PLY formats maps quaternions as [w, x, y, z]
        vertex_data['rot_0'] = quats[:, 0]
        vertex_data['rot_1'] = quats[:, 1]
        vertex_data['rot_2'] = quats[:, 2]
        vertex_data['rot_3'] = quats[:, 3]

        # child no and start
        vertex_data['child_count'] = child_count.flatten()
        vertex_data['child_start'] = child_start.flatten()

        # Write Binary PLY Header
        header = f"""ply
format binary_little_endian 1.0
element vertex {num_splats}
property float x
property float y
property float z
property float nx
property float ny
property float nz
property float f_dc_0
property float f_dc_1
property float f_dc_2
property float opacity
property float scale_0
property float scale_1
property float scale_2
property float rot_0
property float rot_1
property float rot_2
property float rot_3
property ushort child_count
property uint child_start
end_header
"""

        with open(output_path, 'wb') as f:
            f.write(header.encode('utf-8'))
            f.write(vertex_data.tobytes())
            
        print(f"Successfully exported {num_splats} splats to standard PLY file: '{output_path}'")
    
    def save_numpy(self, output_path):
            """Saves all extracted and combined properties into a single packed 
            NumPy archive (.npz file) safely handling dictionary structures."""
            if not self.combined_data:
                raise ValueError("No data has been loaded or combined yet.")
                        
            # 2. Write archive directly to prevent keyword argument parsing edge cases
            np.savez_compressed(output_path, self.combined_data)
            print(f"Successfully archived all combined splat arrays to: '{output_path}'")

def main():
    parser = argparse.ArgumentParser(
        description="World Labs .rad to Hierarchical PLY Converter (Spark 2.0)"
    )
    
    # Required arguments
    parser.add_argument("input", help="Path to the input .rad file")
    
    # Optional arguments
    parser.add_argument("-o", "--output", help="Path to save the .ply file (default: input name + .ply)")
    parser.add_argument("-n", "--save-numpy", help="Path to save the .npz file (default: input name + .npz)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print detailed metadata")
    
    args = parser.parse_args()

    # Handle default output path
    if not args.output:
        args.output = os.path.splitext(args.input)[0] + ".ply"

    # Handle default npz path
    if not args.save_numpy:
        args.save_numpy = os.path.splitext(args.input)[0] + ".npz"

    try:
        decoder = RadDecoder()
        decoder.decode(args.input)
        print("Done parsing!")
        decoder.to_ply(args.output)
        print("Done Converting!")
        decoder.save_numpy(args.save_numpy)
        print("Done Saving!")
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    main()