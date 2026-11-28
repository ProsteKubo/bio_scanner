package bio.scanner;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import com.google.gson.*;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.dataformat.cbor.CBORFactory;
import com.machinezoo.sourceafis.*;

/** Small JSON-lines adapter around the unmodified SourceAFIS library. */
public class ReferenceMatcher {
    static final Gson JSON = new Gson();
    static final ObjectMapper CBOR = new ObjectMapper(new CBORFactory());
    static final Map<String, FingerprintTemplate> GALLERY = new LinkedHashMap<>();
    static FingerprintTemplate decode(String value) {
        return new FingerprintTemplate(Base64.getDecoder().decode(value));
    }
    static Object process(JsonObject request) throws Exception {
        switch (request.get("op").getAsString()) {
        case "extract": {
            byte[] image = Base64.getDecoder().decode(request.get("image").getAsString());
            var options = new FingerprintImageOptions().dpi(request.get("dpi").getAsDouble());
            byte[] template = new FingerprintTemplate(new FingerprintImage(image, options)).toByteArray();
            // Read the documented serialized representation for this pinned version.
            int count = CBOR.readTree(template).get("types").asText().length();
            return Map.of("template", Base64.getEncoder().encodeToString(template), "minutiae", count);
        }
        case "gallery": {
            var next = new LinkedHashMap<String, FingerprintTemplate>();
            for (var item : request.getAsJsonArray("entries")) {
                var entry = item.getAsJsonObject();
                next.put(entry.get("id").getAsString(), decode(entry.get("template").getAsString()));
            }
            GALLERY.clear(); GALLERY.putAll(next);
            return Map.of("references", GALLERY.size());
        }
        case "match": {
            var matcher = new FingerprintMatcher(decode(request.get("template").getAsString()));
            var scores = new LinkedHashMap<String, Double>();
            for (var entry : GALLERY.entrySet()) scores.put(entry.getKey(), matcher.match(entry.getValue()));
            return Map.of("scores", scores);
        }
        default: throw new IllegalArgumentException("Unknown matcher operation");
        }
    }
    public static void main(String[] args) throws Exception {
        var input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        var output = new PrintWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8), true);
        for (String line; (line = input.readLine()) != null;) {
            try { output.println(JSON.toJson(process(JsonParser.parseString(line).getAsJsonObject()))); }
            catch (Exception error) { output.println(JSON.toJson(Map.of("error", error.getClass().getSimpleName() + ": " + error.getMessage()))); }
        }
    }
}
