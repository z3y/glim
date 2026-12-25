using System;

namespace Glim
{
    /// <summary>
    /// Replaces the light probe data in a binary lighting data asset saved by unity.
    ///
    /// The file has a header, metadata (type layouts, object table, references) and the data of the objects.
    /// Only the object table and the data have to change, everything else is copied.
    /// Unity crashes when it loads a malformed file, so nothing is written unless all of it is as expected.
    /// </summary>
    public static class LightProbesBinary
    {
        // ids of the only two objects in the file
        public const long LightProbesID = 25800000;
        public const long LightingDataID = 112000000;

        // 22 in 2022.3 and 6000.0, 23 in 6000.6, 26 in 6000.7
        private const uint MinVersion = 22;
        private const uint MaxVersion = 26;

        private const int HeaderSize = 48;
        private const int FileSizePosition = 24;
        private const int Alignment = 16;

        // object table entry: long id, long offset, uint size, int type
        private const int EntrySize = 24;
        private const int EntryOffset = 8;
        private const int EntryDataSize = 16;

        /// <summary>
        /// Returns the new file, or null if the format isn't known
        /// </summary>
        /// <param name="file">The asset file, light probes have to be the first object</param>
        /// <param name="current">The light probe data that is in the file, used to check the layout</param>
        /// <param name="replacement">The light probe data to write</param>
        public static byte[] Replace(byte[] file, byte[] current, byte[] replacement)
        {
            if (file.Length < HeaderSize)
            {
                return null;
            }

            uint version = (uint)(ReadInt64BigEndian(file, 8) >> 32);
            bool bigEndian = file[16] != 0;
            long fileSize = ReadInt64BigEndian(file, FileSizePosition);
            long dataOffset = ReadInt64BigEndian(file, 32);

            if (version < MinVersion || version > MaxVersion || bigEndian ||
                fileSize != file.Length || dataOffset < HeaderSize || dataOffset > fileSize)
            {
                return null;
            }

            int probesEntry = FindEntry(file, (int)dataOffset, LightProbesID);
            int lightingEntry = FindEntry(file, (int)dataOffset, LightingDataID);
            if (probesEntry < 0 || lightingEntry < 0)
            {
                return null;
            }

            long probesOffset = BitConverter.ToInt64(file, probesEntry + EntryOffset);
            long probesSize = BitConverter.ToUInt32(file, probesEntry + EntryDataSize);
            long lightingOffset = BitConverter.ToInt64(file, lightingEntry + EntryOffset);
            long lightingSize = BitConverter.ToUInt32(file, lightingEntry + EntryDataSize);

            // the two objects have to be all of the data
            long gap = lightingOffset - probesSize;
            if (probesOffset != 0 || gap < 0 || gap >= Alignment || dataOffset + lightingOffset + lightingSize != fileSize)
            {
                return null;
            }

            // the data before is from the base classes, some versions have more fields after
            var probesData = file.AsSpan((int)dataOffset, (int)probesSize);
            int start = probesData.IndexOf(current);
            if (start < 0 || probesData.LastIndexOf(current) != start)
            {
                return null;
            }

            var before = probesData.Slice(0, start);
            var after = probesData.Slice(start + current.Length);

            int newProbesSize = before.Length + replacement.Length + after.Length;
            int newLightingOffset = (newProbesSize + Alignment - 1) / Alignment * Alignment;

            var result = new byte[dataOffset + newLightingOffset + lightingSize];
            var resultData = result.AsSpan((int)dataOffset);

            file.AsSpan(0, (int)dataOffset).CopyTo(result);
            before.CopyTo(resultData);
            replacement.CopyTo(resultData.Slice(before.Length));
            after.CopyTo(resultData.Slice(before.Length + replacement.Length));
            file.AsSpan((int)(dataOffset + lightingOffset), (int)lightingSize).CopyTo(resultData.Slice(newLightingOffset));

            BitConverter.GetBytes((uint)newProbesSize).CopyTo(result, probesEntry + EntryDataSize);
            BitConverter.GetBytes((long)newLightingOffset).CopyTo(result, lightingEntry + EntryOffset);
            for (int i = 0; i < 8; i++)
            {
                result[FileSizePosition + i] = (byte)((long)result.Length >> (56 - i * 8));
            }

            return result;
        }

        private static int FindEntry(byte[] file, int metadataEnd, long id)
        {
            int found = -1;
            for (int i = HeaderSize; i + EntrySize <= metadataEnd; i += 4)
            {
                if (BitConverter.ToInt64(file, i) != id)
                {
                    continue;
                }
                if (found >= 0)
                {
                    return -1; // ambiguous
                }
                found = i;
            }
            return found;
        }

        private static long ReadInt64BigEndian(byte[] file, int position)
        {
            long value = 0;
            for (int i = 0; i < 8; i++)
            {
                value = (value << 8) | file[position + i];
            }
            return value;
        }
    }
}
